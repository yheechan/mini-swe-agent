import json
from pathlib import Path

import pytest
import yaml

from minisweagent.agents.liveplan import AGENT_PLANNER, LivePlanAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicToolcallModel
from minisweagent.run.benchmarks.swebench import process_instance
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager
from tests.agents.test_intervention import SUBMIT, TOOLCALL_MODEL, interventions, toolcall_outputs

AGENT_CONFIG = {"system_template": "You are a helpful assistant.", "instance_template": "{{task}}", "cost_limit": 0}
FIXED = ["cat a.py", "sed -i 's/a/b/' a.py", "python -m pytest tests/test_a.py", SUBMIT]
"""Navigate, patch, test, submit: the intended plan, no rule fires."""


@pytest.fixture
def mock_refiner(tmp_path: Path) -> str:
    """LivePlan's refiner config with its own MockModel (no API call)."""
    config = yaml.safe_load((AGENT_PLANNER / "plan_refiner/config/default.yaml").read_text())
    config["external_planner"]["model"] = {"model_class": "mock", "model_name": "mock"}
    path = tmp_path / "refiner.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


def make_agent(tmp_path: Path, *commands: str, **config) -> LivePlanAgent:
    (tmp_path / "a.py").write_text("a = 1\n")
    return LivePlanAgent(
        DeterministicToolcallModel(outputs=toolcall_outputs(*commands)),
        LocalEnvironment(cwd=str(tmp_path)),
        **AGENT_CONFIG | {"liveplan_mode": "monitor"} | config,
    )


def commands(agent: LivePlanAgent) -> list[str]:
    return [a["command"] for m in agent.messages if m.get("role") == "assistant" for a in m["extra"]["actions"]]


def test_intended_plan_runs_without_firings(tmp_path):
    agent = make_agent(tmp_path, *FIXED)
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    assert interventions(agent) == []
    assert commands(agent) == FIXED
    assert [event.step_index for event, _, _ in agent.trajectory] == [0, 1, 2]  # the submit ends the run first
    assert (tmp_path / "a.py").read_text() == "b = 1\n"


def test_blocking_rule_removes_planned_message(tmp_path):
    agent = make_agent(tmp_path, "cat a.py", SUBMIT, *FIXED[1:])
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    (record,) = interventions(agent)
    assert record["rules"] == ["plan_compliance"]
    assert record["blocking"] is True
    assert record["planned_commands"] == [SUBMIT]
    assert record["planned_message"]["extra"]["actions"][0]["command"] == SUBMIT
    assert commands(agent) == ["cat a.py", *FIXED[1:]]  # the blocked submit left the history
    note = next(m for m in agent.messages if "intervention" in m.get("extra", {}))
    assert note["role"] == "user" and note["content"].startswith("Plan compliance violation:")
    assert agent.messages[agent.messages.index(note) - 1]["role"] == "tool"  # right after cat's output
    assert [event.step_index for event, _, _ in agent.trajectory] == [0, 1, 2]  # the blocked step did not count
    info = agent.serialize()["info"]
    assert info["intervention_stats"]["by_trigger"] == {"plan_compliance": 1}
    assert info["liveplan"]["n_blocking"] == 1
    assert info["liveplan"]["agent_planner_commit"].startswith("3c72ab7")


def test_non_blocking_rule_runs_then_message(tmp_path):
    navigation = [f"cat a.py | head -{i + 1}" for i in range(7)]
    agent = make_agent(tmp_path, *navigation, *FIXED[1:])
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    (record,) = interventions(agent)
    assert record["rules"] == ["dwell_L_navigate"]
    assert record["blocking"] is False
    assert "planned_message" not in record
    assert commands(agent) == [*navigation, *FIXED[1:]]
    note = next(i for i, m in enumerate(agent.messages) if "intervention" in m.get("extra", {}))
    assert agent.messages[note - 1]["role"] == "tool" and "a = 1" in agent.messages[note - 1]["content"]
    assert agent.messages[note - 2]["extra"]["actions"][0]["command"] == navigation[-1]
    assert agent.messages[note]["content"].startswith("You seem to navigate between files")


def test_refiner_guidance_and_cooldown(tmp_path, mock_refiner):
    # the submit is blocked (plan compliance: refiner), the repeated ls too (self loop, within the cooldown: monitor)
    agent = make_agent(
        tmp_path, "cat a.py", SUBMIT, "ls", "ls", *FIXED[1:], liveplan_mode="refiner", refiner_config=mock_refiner
    )
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    first, second = interventions(agent)
    assert first["source"] == "refiner" and first["rules"] == ["plan_compliance"]
    assert first["refiner"]["model_name"] == "mock"
    assert first["refiner"]["cost"] == 0.015
    assert first["refiner"]["state_summary"]["rule_triggers"] == []  # plan_compliance is not shown to the refiner
    assert second["source"] == "monitor" and "oscillation_self_loop" in second["rules"] and second["blocking"]
    notes = [m["content"] for m in agent.messages if "intervention" in m.get("extra", {})]
    assert notes[0].startswith("[Plan Refiner Guidance]\n\n### Customized High-Level Plan")
    assert "<analysis>" not in notes[0]
    assert notes[1] == second["monitor_message"]
    assert commands(agent) == ["cat a.py", "ls", *FIXED[1:]]
    assert agent.last_refinement_step == 1 and agent.last_guidance.startswith("### Customized High-Level Plan")
    stats = agent.serialize()["info"]["intervention_stats"]
    assert (stats["n_interventions"], stats["generator_calls"], stats["generator_cost"]) == (2, 1, 0.015)
    assert agent.cost == 7.0  # one per model call, blocked ones too; the refiner's cost is kept apart


def test_refiner_sees_outputs_of_the_steps_that_ran(tmp_path, mock_refiner):
    agent = make_agent(tmp_path, "cat a.py", SUBMIT, *FIXED[1:], liveplan_mode="refiner", refiner_config=mock_refiner)
    agent.run("Fix it")
    event, thought, observation = agent.trajectory[0]
    assert (event.step_index, event.command, thought) == (0, "cat a.py", "")
    assert "<returncode>0</returncode>" in observation and "a = 1" in observation
    assert all(SUBMIT not in event.command for event, _, _ in agent.trajectory)


def test_builtin_config_runs_through_process_instance(tmp_path, mock_refiner):
    agent_config = get_config_from_spec("swebench_liveplan.yaml")["agent"]
    assert agent_config["agent_class"] == "liveplan" and agent_config["liveplan_mode"] == "refiner"
    (tmp_path / "a.py").write_text("a = 1\n")
    config = {
        "agent": AGENT_CONFIG | agent_config | {"refiner_config": mock_refiner},
        "environment": {"environment_class": "local", "cwd": str(tmp_path)},
        "model": {
            "model_class": TOOLCALL_MODEL,
            "model_name": "deterministic",
            "outputs": toolcall_outputs("cat a.py", SUBMIT, *FIXED[1:]),
        },
    }
    process_instance(
        {"instance_id": "test-1", "problem_statement": "Fix it"}, tmp_path, config, RunBatchProgressManager(1)
    )
    info = json.loads((tmp_path / "test-1" / "test-1.traj.json").read_text())["info"]
    assert info["exit_status"] == "Submitted"
    assert info["config"]["agent_type"].endswith("LivePlanAgent")
    assert info["intervention_stats"]["generator_calls"] == 1
    assert info["liveplan"]["mode"] == "refiner"

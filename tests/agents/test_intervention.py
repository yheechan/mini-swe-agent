import json
from pathlib import Path

import pytest

from minisweagent.agents.interactive_intervention import InteractiveInterventionAgent
from minisweagent.agents.intervention import InterventionAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from minisweagent.run.benchmarks.swebench import process_instance
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager
from minisweagent.utils.serialize import recursive_merge

TOOLCALL_MODEL = "minisweagent.models.test_models.DeterministicToolcallModel"
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
AGENT_CONFIG = {
    "system_template": "You are a helpful assistant.",
    "instance_template": "{{task}}",
    "cost_limit": 0,
    "inject_template": "Check your edits: {{ edited_files }} {{ planned_kinds }}",
    "hijack_template": "A reviewer ran: {{ command }}",
    "both_template": "Check now: {{ edited_files }}",
}


def toolcall_outputs(*commands: str) -> list[dict]:
    """One model response per command, each with one bash tool call."""
    return [
        make_toolcall_output(
            None,
            [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": c})},
                }
            ],
            [{"command": c, "tool_call_id": f"call_{i}"}],
        )
        for i, c in enumerate(commands)
    ]


def make_agent(tmp_path: Path, *commands: str, **config) -> InterventionAgent:
    model = DeterministicToolcallModel(outputs=toolcall_outputs(*commands))
    return InterventionAgent(model, LocalEnvironment(cwd=str(tmp_path)), **(AGENT_CONFIG | config))


def interventions(agent: InterventionAgent) -> list[dict]:
    return [m["extra"]["intervention"] for m in agent.messages if "intervention" in m.get("extra", {})]


def record(**paths: list[str]) -> dict:
    """A docker_snapshot change record, e.g. record(original_modified=["a.py"])."""
    changed = {"original": {"modified": [], "deleted": []}, "new": {"created": [], "modified": [], "deleted": []}}
    for key, value in paths.items():
        group, kind = key.split("_")
        changed[group][kind] = value
    return changed


def generator(*outputs: dict) -> dict:
    return {
        "model": {"model_class": TOOLCALL_MODEL, "model_name": "reviewer", "outputs": list(outputs)},
        "template": "{{ trajectory }}",
    }


class NoCommandGenerator:
    """Gives no command, like a model that answers without a tool call."""

    def __init__(self, *, cost: float):
        self.cost = cost

    def generate(self, agent: InterventionAgent, reason: dict) -> tuple[str, dict]:
        extra = {"cost": self.cost, "response": {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}}
        raise FormatError({"role": "user", "content": "No tool calls found", "extra": extra})


class TextGenerator(NoCommandGenerator):
    """Answers in a text-based model's format, not with a tool call."""

    def generate(self, agent: InterventionAgent, reason: dict) -> tuple[str, dict]:
        message = {"role": "assistant", "content": "```bash\nls\n```", "extra": {"actions": [{"command": "ls"}]}}
        return "ls", {"cost": self.cost, "message": message}


class EmptyCommandGenerator(NoCommandGenerator):
    """Gives an empty command, like a tool call with an empty argument."""

    def generate(self, agent: InterventionAgent, reason: dict) -> tuple[str, dict]:
        return "  ", {"cost": self.cost}


def test_inject_replaces_unchecked_command(tmp_path):
    agent = make_agent(tmp_path, "echo 'x = 1' > fix.py", "cat fix.py", "python3 -m py_compile fix.py", SUBMIT)
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    roles = [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
        "assistant",
        "tool",
        "assistant",
        "exit",
    ]
    assert [m["role"] for m in agent.messages] == roles
    assert agent.messages[5]["tool_call_id"] == "call_1"
    assert agent.messages[5]["extra"]["exception_info"] == "action was not executed"
    assert agent.messages[6]["content"] == "Check your edits: ['fix.py'] [['read']]"
    assert interventions(agent) == [
        {
            "method": "inject",
            "planned_commands": ["cat fix.py"],
            "edited_files": ["fix.py"],
            "planned_kinds": [["read"]],
        }
    ]
    info = agent.serialize()["info"]
    assert info["intervention_stats"]["n_interventions"] == 1
    assert list(info["trigger"]) == ["parser_version"] and info["trigger"]["parser_version"]


def test_hijack_runs_generated_command(tmp_path):
    check = "python3 -m py_compile fix.py && echo CHECKED"
    agent = make_agent(
        tmp_path,
        "echo 'x = 1' > fix.py",
        "cat fix.py",
        SUBMIT,
        intervention_method="hijack",
        generator_kwargs=generator(*toolcall_outputs(check)),
    )
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    roles = ["system", "user", "assistant", "tool", "assistant", "tool", "user", "user", "assistant", "exit"]
    assert [m["role"] for m in agent.messages] == roles
    assert agent.messages[5]["extra"]["exception_info"] == "action was not executed"
    note, output = agent.messages[6], agent.messages[7]
    assert note["content"] == f"A reviewer ran: {check}"
    assert note["extra"]["actions"] == [{"command": check}]
    assert note["extra"]["intervention"]["generator"]["model_name"] == "reviewer"
    assert output["extra"]["returncode"] == 0 and "CHECKED" in output["content"]
    info = agent.serialize()["info"]
    assert info["model_stats"]["instance_cost"] == 3.0
    assert info["intervention_stats"] == {
        "n_interventions": 1,
        "n_generator_failures": 0,
        "generator_calls": 1,
        "generator_cost": 1.0,
    }


def test_both_writes_generated_command_as_agents_own(tmp_path):
    check = "python3 -m py_compile fix.py && echo CHECKED"
    generated = toolcall_outputs(check)
    agent = make_agent(
        tmp_path,
        "echo 'x = 1' > fix.py",
        "cat fix.py",
        SUBMIT,
        intervention_method="both",
        generator_kwargs=generator(*generated),
        output_path=tmp_path / "traj.json",
    )
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    roles = ["system", "user", "assistant", "tool", "user", "assistant", "tool", "assistant", "exit"]
    assert [m["role"] for m in agent.messages] == roles
    request, written, output = agent.messages[4:7]
    assert request["content"] == "Check now: ['fix.py']"
    assert written["content"] is None and written["tool_calls"] == generated[0]["tool_calls"]
    assert written["extra"]["actions"] == [{"command": check, "tool_call_id": "call_0"}]
    assert output["tool_call_id"] == "call_0" and output["extra"]["returncode"] == 0 and "CHECKED" in output["content"]
    assert not any("cat fix.py" in json.dumps(m.get("tool_calls")) for m in agent.messages)
    record = written["extra"]["intervention"]
    assert record["method"] == "both" and record["planned_commands"] == ["cat fix.py"]
    assert record["planned_message"]["extra"]["actions"] == [{"command": "cat fix.py", "tool_call_id": "call_1"}]
    assert record["generator"]["model_name"] == "reviewer"
    assert json.loads((tmp_path / "traj.json").read_text())["messages"][5]["extra"]["intervention"]["method"] == "both"
    info = agent.serialize()["info"]
    assert info["model_stats"]["instance_cost"] == 3.0
    assert info["intervention_stats"] == {
        "n_interventions": 1,
        "n_generator_failures": 0,
        "generator_calls": 1,
        "generator_cost": 1.0,
    }


def test_both_needs_generator_in_agents_format(tmp_path):
    agent = make_agent(
        tmp_path,
        "echo 'x = 1' > fix.py",
        "cat fix.py",
        intervention_method="both",
        generator_class=f"{__name__}.TextGenerator",
        generator_kwargs={"cost": 0.5},
    )
    with pytest.raises(ValueError, match="share a format"):
        agent.run("Fix it")
    assert agent.messages[-1]["extra"]["exit_status"] == "ValueError"
    assert agent.messages[-2]["extra"]["actions"][0]["command"] == "cat fix.py"


@pytest.mark.parametrize(
    ("generator_class", "generator_record"),
    [
        (
            "NoCommandGenerator",
            {
                "cost": 0.5,
                "message": {
                    "role": "user",
                    "content": "No tool calls found",
                    "extra": {"cost": 0.5, "response": {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}},
                },
            },
        ),
        ("EmptyCommandGenerator", {"cost": 0.5}),
    ],
)
@pytest.mark.parametrize("method", ["hijack", "both"])
def test_hijack_without_generated_command_runs_planned_command(tmp_path, generator_class, generator_record, method):
    agent = make_agent(
        tmp_path,
        "echo 'x = 1' > fix.py",
        "cat fix.py",
        SUBMIT,
        intervention_method=method,
        generator_class=f"{__name__}.{generator_class}",
        generator_kwargs={"cost": 0.5},
        output_path=tmp_path / "traj.json",
    )
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    assert interventions(agent) == []
    assert "x = 1" in agent.messages[5]["content"]
    assert sum("generator_failure" in m.get("extra", {}) for m in agent.messages) == 1
    assert json.loads((tmp_path / "traj.json").read_text())["messages"][4]["extra"]["generator_failure"] == {
        "method": method,
        "planned_commands": ["cat fix.py"],
        "edited_files": ["fix.py"],
        "planned_kinds": [["read"]],
        "generator": generator_record,
    }
    assert agent.intervention_stats == {
        "n_interventions": 0,
        "n_generator_failures": 1,
        "generator_calls": 1,
        "generator_cost": 0.5,
    }


@pytest.mark.parametrize(
    ("commands", "expected"),
    [
        (["echo 'x = 1' > fix.py", "echo 'y = 2' >> fix.py", "python3 -m py_compile fix.py", "cat fix.py"], 0),
        (["echo 'x = 1' > fix.py && python3 -m py_compile fix.py", "cat fix.py"], 0),
        (["echo 'x = 1' > fix.py", "python3 fix.py", "cat fix.py"], 0),
        (["echo 'x = 1' > fix.py", "cat fix.py", "grep -n x fix.py"], 1),
        (["echo 'x = 1' > fix.py", SUBMIT], 1),
        (["echo 'x = 1' > fix.py", "git diff", "git status", SUBMIT], 1),
        (["echo 'x = 1' > fix.py", "cat fix.py", "echo 'y = 2' >> fix.py", "ls"], 2),
    ],
)
def test_one_intervention_per_series_of_edits(tmp_path, commands, expected):
    agent = make_agent(tmp_path, *commands, SUBMIT)
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    assert agent.intervention_stats["n_interventions"] == len(interventions(agent)) == expected


def test_max_interventions(tmp_path):
    commands = ["echo 'x = 1' > fix.py", "cat fix.py", "echo 'y = 2' >> fix.py", "ls", SUBMIT]
    agent = make_agent(tmp_path, *commands, max_interventions=1)
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    assert [i["planned_commands"] for i in interventions(agent)] == [["cat fix.py"]]


@pytest.mark.parametrize(
    ("command", "changed", "armed", "edited_files"),
    [
        ("sed -i 's/a/b/' lib/a.py", record(original_modified=["lib/a.py"]), True, ["lib/a.py"]),
        (
            "sed -i 's/a/b/' lib/a.py && python -m pytest tests/test_a.py",
            record(original_modified=["lib/a.py"]),
            False,
            [],
        ),
        (
            "python -m pytest tests; sed -i 's/a/b/' lib/a.py",
            record(original_modified=["lib/a.py"]),
            True,
            ["lib/a.py"],
        ),
        ("python fix.py", record(original_modified=["lib/a.py"]), True, ["lib/a.py"]),
        ("python fix.py && python -m pytest", record(original_modified=["lib/a.py"]), False, []),
        ("cat > repro.py <<'EOF'\nprint(1)\nEOF\npython repro.py", record(new_created=["repro.py"]), False, []),
        ("git checkout lib/a.py", record(original_modified=["lib/a.py"]), False, []),
        ("sed -i 's/a/b/' lib/a.py; git checkout lib/a.py", record(original_modified=["lib/a.py"]), False, []),
        ("git stash; sed -i 's/a/b/' lib/a.py", record(original_modified=["lib/a.py"]), True, ["lib/a.py"]),
        ("git diff -- lib/a.py > patch.txt", record(new_created=["patch.txt"]), False, []),
        ("go build ./...", record(new_created=["flipt"]), False, []),
        ("rm reproduce.py", record(new_deleted=["reproduce.py"]), False, []),
        ("cat > /tmp/repro.py <<'EOF'\nprint(1)\nEOF", record(), False, []),
        ("sed -i 's/a/b/' lib/a.py", None, True, ["lib/a.py"]),
        ("cat > /tmp/repro.py <<'EOF'\nprint(1)\nEOF", None, False, []),
        ("cat lib/a.py", None, False, []),
    ],
)
def test_edit_then_verify_trigger_update(tmp_path, command, changed, armed, edited_files):
    agent = make_agent(tmp_path)
    agent.trigger.update(agent, {"extra": {"actions": [{"command": command}]}}, [{"extra": {"changed": changed}}])
    assert (agent.trigger.armed, agent.trigger.edited_files) == (armed, edited_files)


def test_edit_then_verify_trigger_reads_scripts_the_run_wrote(tmp_path):
    """The run wrote fix.py, which does not name lib/a.py: the parser pins that change on the install, not the script."""
    run = {"command": "python fix.py && pip install -e ."}
    changed = {"extra": {"changed": record(original_modified=["lib/a.py"])}}
    agent = make_agent(tmp_path)
    write = {"command": "cat > fix.py <<'EOF'\nprint('hi')\nEOF"}
    agent.trigger.update(agent, {"extra": {"actions": [write, run]}}, [{"extra": {"changed": record()}}, changed])
    assert agent.trigger.bodies == {str(tmp_path / "fix.py"): "print('hi')"}
    assert (agent.trigger.armed, agent.trigger.edited_files) == (False, [])
    unknown = make_agent(tmp_path)  # without fix.py's body, the script may have edited lib/a.py
    unknown.trigger.update(unknown, {"extra": {"actions": [run]}}, [changed])
    assert (unknown.trigger.armed, unknown.trigger.edited_files) == (True, ["lib/a.py"])


@pytest.mark.parametrize(
    ("planned", "reason"),
    [
        (["cat lib/a.py"], {"edited_files": ["lib/a.py"], "planned_kinds": [["read"]]}),
        ([f"{SUBMIT} && cat patch.txt"], {"edited_files": ["lib/a.py"], "planned_kinds": [["submit", "read"]]}),
        (["grep -rn foo lib/"], {"edited_files": ["lib/a.py"], "planned_kinds": [["search"]]}),
        (["git diff -- lib/a.py > patch.txt"], None),
        (["cd /app && git diff lib/a.py | head -50"], None),
        (["git status"], None),
        (["git checkout -- lib/a.py"], None),
        (["sed -i 's/b/c/' lib/a.py"], None),
        (["python -m py_compile lib/a.py"], None),
        (["cat lib/a.py", "python -m pytest tests/"], None),
    ],
)
def test_edit_then_verify_trigger_check(tmp_path, planned, reason):
    agent = make_agent(tmp_path)
    edit = {"extra": {"actions": [{"command": "sed -i 's/a/b/' lib/a.py"}]}}
    agent.trigger.update(agent, edit, [{"extra": {"changed": record(original_modified=["lib/a.py"])}}])
    assert agent.trigger.check(agent, {"extra": {"actions": [{"command": c} for c in planned]}}) == reason


def test_process_instance_uses_agent_class(tmp_path):
    config = {
        "agent": AGENT_CONFIG | {"agent_class": "intervention"},
        "environment": {"environment_class": "local", "cwd": str(tmp_path)},
        "model": {
            "model_class": TOOLCALL_MODEL,
            "model_name": "deterministic",
            "outputs": toolcall_outputs("echo 'x = 1' > fix.py", "cat fix.py", SUBMIT),
        },
    }
    process_instance(
        {"instance_id": "test-1", "problem_statement": "Fix it"}, tmp_path, config, RunBatchProgressManager(1)
    )
    info = json.loads((tmp_path / "test-1" / "test-1.traj.json").read_text())["info"]
    assert info["exit_status"] == "Submitted"
    assert info["config"]["agent_type"].endswith(".ProgressTrackingInterventionAgent")
    assert info["intervention_stats"]["n_interventions"] == 1


def test_interactive_agent_with_builtin_config(tmp_path):
    config = recursive_merge(get_config_from_spec("swebench.yaml"), get_config_from_spec("swebench_intervention.yaml"))
    agent_config = {k: v for k, v in config["agent"].items() if k != "agent_class"}
    agent = InteractiveInterventionAgent(
        DeterministicToolcallModel(outputs=toolcall_outputs("echo 'x = 1' > fix.py", "cat fix.py", SUBMIT)),
        LocalEnvironment(cwd=str(tmp_path)),
        **agent_config | {"mode": "yolo", "confirm_exit": False},
    )
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    assert agent.messages[6]["content"].startswith(
        "<intervention>\nYour planned command was not executed: you edited fix.py and have not checked these edits yet."
    )
    assert "6. For each existing test that could fail" in agent.messages[6]["content"]
    assert 'echo "TODO: <requirement>"' in agent.messages[6]["content"]

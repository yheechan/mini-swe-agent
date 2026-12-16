from pathlib import Path

import pytest
from pydantic import ValidationError

from minisweagent.environments.local import LocalEnvironment
from minisweagent.intervention.agent import InterventionAgent, InterventionAgentConfig
from minisweagent.intervention.triggers.base import Trigger
from minisweagent.models.test_models import DeterministicToolcallModel
from tests.agents.test_intervention import (
    AGENT_CONFIG,
    LEGACY_CONFIG,
    PROMPTS,
    SUBMIT,
    interventions,
    make_agent,
    toolcall_outputs,
)

BASE = {"system_template": "s", "instance_template": "i"}
MULTI = {"trigger_class": "multi", "trigger_kwargs": {"triggers": ["edit_then_verify", {"class": "patch_then_read"}]}}


@pytest.mark.parametrize(
    ("old", "prompts"),
    [
        (
            {
                "inject_template": "I",
                "hijack_template": "H",
                "both_template": "B",
                "generator_kwargs": {"template": "G"},
            },
            {"edit_then_verify": {"inject": "I", "hijack": "H", "both": "B", "generator": "G"}},
        ),
        (
            MULTI
            | {
                "inject_template": "I",
                "hijack_template": "H",
                "both_template": "B",
                "templates": {"patch_then_read": {"inject": "PI"}},
                "generator_kwargs": {"template": "G", "templates": {"patch_then_read": "PG"}},
            },
            {
                "edit_then_verify": {"inject": "I", "hijack": "H", "both": "B", "generator": "G"},
                "patch_then_read": {"inject": "PI", "hijack": "H", "both": "B", "generator": "PG"},
            },
        ),
    ],
)
def test_legacy_prompt_fields_map_to_prompts(old, prompts):
    config = InterventionAgentConfig(**BASE, **old)
    assert config.prompts == prompts
    assert config.generator_kwargs == {}
    assert "inject_template" not in config.model_dump() and "templates" not in config.model_dump()


def test_legacy_and_new_prompts_conflict():
    with pytest.raises(ValidationError, match="edit_then_verify.inject is given both"):
        InterventionAgentConfig(**BASE, inject_template="I", prompts={"edit_then_verify": {"inject": "other"}})
    config = InterventionAgentConfig(**BASE, inject_template="I", prompts={"edit_then_verify": {"inject": "I"}})
    assert config.prompts == {"edit_then_verify": {"inject": "I"}}


@pytest.mark.parametrize(
    ("config", "missing"),
    [
        ({}, "edit_then_verify.inject"),
        (
            {"intervention_method": "hijack", "prompts": {"edit_then_verify": {"hijack": "H"}}},
            "edit_then_verify.generator",
        ),
        (MULTI | {"prompts": {"edit_then_verify": {"inject": "I"}}}, "patch_then_read.inject"),
    ],
)
def test_missing_prompts_fail_at_start(config, missing):
    with pytest.raises(ValidationError, match=f"Missing prompts.*{missing}"):
        InterventionAgentConfig(**BASE, **config)


def test_legacy_config_runs_as_before(tmp_path):
    """An agent built from a config recorded before the prompts schema intervenes with the same messages."""
    agents = []
    for name, config in (("new", AGENT_CONFIG), ("old", LEGACY_CONFIG)):
        (tmp_path / name).mkdir()
        model = DeterministicToolcallModel(outputs=toolcall_outputs("echo 'x = 1' > fix.py", "cat fix.py", SUBMIT))
        agents.append(InterventionAgent(model, LocalEnvironment(cwd=str(tmp_path / name)), **config))
        agents[-1].run("Fix it")
    new, old = agents
    assert [m.get("content") for m in new.messages] == [m.get("content") for m in old.messages]
    assert interventions(new) == interventions(old) != []
    assert old.config.prompts == {"edit_then_verify": {k: v for k, v in PROMPTS.items() if k != "generator"}}


class UndoOnce(Trigger):
    """Undoes the first step that ran, as the surprisal trigger's rollback does."""

    def __init__(self):
        super().__init__()
        self.done, self.updates = False, []

    def check_after(self, agent, message, observations):
        if self.done:
            return None
        self.done = True
        return {"why": "undone"}

    def update(self, agent, message, observations):
        self.updates.append(message["extra"]["actions"][0]["command"])


def test_multi_passes_on_check_after(tmp_path: Path):
    undo = f"{__name__}.UndoOnce"
    agent = make_agent(
        tmp_path,
        "echo 'x = 1' > fix.py",
        "python3 -m py_compile fix.py",
        SUBMIT,
        trigger_class="multi",
        trigger_kwargs={"triggers": ["edit_then_verify", undo]},
        prompts={undo: {"inject": "Undone: {{ why }}"}} | AGENT_CONFIG["prompts"],
    )
    agent.run("Fix it")
    [record] = interventions(agent)
    assert (record["trigger"], record["why"], record["planned_commands"]) == (undo, "undone", ["echo 'x = 1' > fix.py"])
    assert record["undone_observations"][0]["extra"]["returncode"] == 0
    assert [m["content"] for m in agent.messages if "intervention" in m.get("extra", {})] == ["Undone: undone"]
    assert "not executed" in agent.messages[3]["content"]
    # the undone step is not seen by update; the steps after it are
    assert agent.trigger.triggers[undo].updates == ["python3 -m py_compile fix.py"]

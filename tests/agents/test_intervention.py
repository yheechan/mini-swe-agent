import json
from dataclasses import asdict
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
PROMPTS = {
    "inject": "Check your edits: {{ edited_files }} {{ planned_kinds }}",
    "hijack": "A reviewer ran: {{ command }}",
    "both": "Check now: {{ edited_files }}",
    "generator": "{{ trajectory }}",
}
AGENT_CONFIG = {
    "system_template": "You are a helpful assistant.",
    "instance_template": "{{task}}",
    "cost_limit": 0,
    "prompts": {trigger: PROMPTS for trigger in ("edit_then_verify", "patch_then_read", "search_then_read")},
}
#: the same prompts in the fields of runs before the prompts schema
LEGACY_CONFIG = {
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
    return InterventionAgent(model, LocalEnvironment(cwd=str(tmp_path)), **recursive_merge(AGENT_CONFIG, config))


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
    }


class NoCommandGenerator:
    """Gives no command, like a model that answers without a tool call."""

    def __init__(self, *, cost: float):
        self.cost = cost

    def generate(self, agent: InterventionAgent, template: str, reason: dict) -> tuple[str, dict]:
        extra = {"cost": self.cost, "response": {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}}
        raise FormatError({"role": "user", "content": "No tool calls found", "extra": extra})


class TextGenerator(NoCommandGenerator):
    """Answers in a text-based model's format, not with a tool call."""

    def generate(self, agent: InterventionAgent, template: str, reason: dict) -> tuple[str, dict]:
        message = {"role": "assistant", "content": "```bash\nls\n```", "extra": {"actions": [{"command": "ls"}]}}
        return "ls", {"cost": self.cost, "message": message}


class EmptyCommandGenerator(NoCommandGenerator):
    """Gives an empty command, like a tool call with an empty argument."""

    def generate(self, agent: InterventionAgent, template: str, reason: dict) -> tuple[str, dict]:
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
            "trigger": "edit_then_verify",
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
        "by_trigger": {"edit_then_verify": 1},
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
        "by_trigger": {"edit_then_verify": 1},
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
        "trigger": "edit_then_verify",
        "edited_files": ["fix.py"],
        "planned_kinds": [["read"]],
        "generator": generator_record,
    }
    assert asdict(agent.stats) == {
        "n_interventions": 0,
        "n_generator_failures": 1,
        "generator_calls": 1,
        "generator_cost": 0.5,
        "by_trigger": {},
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
    assert agent.stats.n_interventions == len(interventions(agent)) == expected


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
        ("sed -i 's/a/b/' lib/a.py; sed -i 's/c/d/' lib/a.py", None, True, ["lib/a.py"]),
        ("cp lib/a.py lib/a.py.bak", record(new_created=["lib/a.py.bak"]), False, []),
        ("cp lib/a.py lib/a.py.backup", None, False, []),
        (
            "cp lib/a.py lib/a.py.orig && sed -i 's/a/b/' lib/a.py",
            record(original_modified=["lib/a.py"], new_created=["lib/a.py.orig"]),
            True,
            ["lib/a.py"],
        ),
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


@pytest.mark.parametrize(
    ("planned", "fires"),
    [
        (["cat lib/a.py"], False),
        (["sed -n '1,40p' ./lib/a.py"], False),
        (["cd {cwd} && grep -n -A3 -B3 'b' {cwd}/lib/a.py"], False),
        (["grep -n b lib/a.py"], False),
        (["cat lib/a.py.backup"], False),  # comparing with the original
        (["grep -A5 b lib/a.py.orig"], False),
        (["cat lib/other.py"], True),
        (["cat lib/other.py.bak"], True),
        (["grep -rn b lib/"], True),
        (["ls lib"], True),
        ([f"{SUBMIT} && cat patch.txt"], True),
    ],
)
def test_edit_then_verify_trigger_continues_on_reads_of_edited_files(tmp_path, planned, fires):
    agent = make_agent(tmp_path, trigger_kwargs={"continue_edited_reads": True})
    ran(agent, "sed -i 's/a/b/' lib/a.py", changed=record(original_modified=["lib/a.py"]))
    reason = agent.trigger.check(agent, plan(*(c.format(cwd=tmp_path) for c in planned)))
    assert (reason is not None) == fires
    assert agent.trigger.armed  # check alone never disarms
    default = make_agent(tmp_path)  # off by default: any read fires
    ran(default, "sed -i 's/a/b/' lib/a.py", changed=record(original_modified=["lib/a.py"]))
    assert default.trigger.check(default, plan("cat lib/a.py")) is not None


def test_edited_reads_continue_series_in_a_run(tmp_path):
    commands = ["echo 'x = 1' > fix.py", "cat fix.py", "grep -n x fix.py", "ls", "python3 -m py_compile fix.py", SUBMIT]
    agent = make_agent(tmp_path, *commands, trigger_kwargs={"continue_edited_reads": True})
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    assert [i["planned_commands"] for i in interventions(agent)] == [["ls"]]


MULTI = {
    "trigger_class": "multi",
    "trigger_kwargs": {"triggers": ["edit_then_verify", "patch_then_read", "search_then_read"]},
    "prompts": {
        "patch_then_read": {"inject": "Read {{ patch_files }}", "hijack": "Patch shown: {{ command }}"},
        "search_then_read": {"inject": "Read one of {{ found_files }}", "hijack": "File read: {{ command }}"},
    },
}


def ran(agent: InterventionAgent, command: str, output: str = "", changed: dict | None = None):
    """Tell the agent's trigger that `command` ran."""
    extra = {"raw_output": output} | ({"changed": changed} if changed is not None else {})
    agent.trigger.update(agent, {"extra": {"actions": [{"command": command}]}}, [{"extra": extra}])


def plan(*commands: str) -> dict:
    return {"extra": {"actions": [{"command": c} for c in commands]}}


@pytest.mark.parametrize(
    ("commands", "patch_files"),
    [
        (["git diff > patch.txt"], ["patch.txt"]),
        (["git diff > /tmp/fix.patch"], ["/tmp/fix.patch"]),
        (["git diff > patch.txt && cat patch.txt"], []),
        (["git diff > patch.txt", "sed -n '1,40p' ./patch.txt"], []),
        (["git diff > patch.txt", "sed -i 's/a/b/' lib/a.py"], []),
        (["git diff > patch.txt", "ls"], ["patch.txt"]),
        (["git diff > patch.txt", "cp lib/a.py lib/a.py.orig"], ["patch.txt"]),
        (["git diff > patch.txt", "git diff > fix.diff"], ["fix.diff"]),
        (["cat lib/a.py"], []),
    ],
)
def test_patch_then_read_trigger_update(tmp_path, commands, patch_files):
    agent = make_agent(tmp_path, trigger_class="patch_then_read")
    for command in commands:
        ran(agent, command)
    assert agent.trigger.patch_files == patch_files


@pytest.mark.parametrize(
    ("planned", "reason"),
    [
        (["cat patch.txt"], None),
        (["ls"], None),  # only a submit fires: work before it is never blocked
        (["cat lib/a.py"], None),
        (["sed -i 's/a/b/' lib/a.py"], None),
        (["git diff > patch.txt"], None),
        ([f"{SUBMIT} && cat patch.txt"], {"patch_files": ["patch.txt"], "planned_kinds": [["submit", "read"]]}),
        (
            ["ls", f"{SUBMIT} && cat patch.txt"],
            {"patch_files": ["patch.txt"], "planned_kinds": [["nav"], ["submit", "read"]]},
        ),
    ],
)
def test_patch_then_read_trigger_check(tmp_path, planned, reason):
    agent = make_agent(tmp_path, trigger_class="patch_then_read")
    assert agent.trigger.check(agent, plan(f"{SUBMIT} && cat patch.txt")) is None  # no patch written
    ran(agent, "git diff > patch.txt")
    assert agent.trigger.check(agent, plan(*planned)) == reason


@pytest.mark.parametrize(
    ("before_submit", "fires"),
    [
        ([], True),
        (["ls"], True),
        (["cat patch.txt"], False),
        (["sed -n '1,40p' {cwd}/patch.txt"], False),
        (["sed -i 's/a/b/' lib/a.py"], False),  # the patch is stale: the edit trigger's business
        (["sed -i 's/a/b/' lib/a.py", "git diff > patch.txt"], True),
    ],
)
def test_patch_then_read_trigger_fires_at_submit(tmp_path, before_submit, fires):
    agent = make_agent(tmp_path, trigger_class="patch_then_read")
    ran(agent, "git diff > patch.txt")
    for command in before_submit:
        ran(agent, command.format(cwd=tmp_path))
    assert (agent.trigger.check(agent, plan(f"{SUBMIT} && cat patch.txt")) is not None) == fires


@pytest.mark.parametrize(
    ("command", "output", "found_files"),
    [
        ("grep -rn foo lib/", "lib/a.py:12:  foo = 1\n./lib/b.py:3:foo\nlib/a.py:20:foo()\n", ["lib/a.py", "lib/b.py"]),
        ("find . -name '*.py'", "./lib/a.py\n./setup.py\n", ["lib/a.py", "setup.py"]),
        ("grep -rl foo {cwd}/lib", "{cwd}/lib/x.go\n", ["lib/x.go"]),
        ("grep -n foo lib/a.py", "12:  foo = 1\n", []),  # a search in a named file shows it
        ("grep -n foo lib/a.py lib/b.py", "lib/a.py:12:  foo = 1\n", []),
        ("grep -rn -A3 foo lib/", "lib/a.py:12:  foo = 1\nlib/a.py-13-  bar\n", []),  # context lines show it
        ("rg -C 2 foo lib", "lib/a.py:12:  foo = 1\n", []),
        ("grep -rn foo lib/ | head -5", "lib/a.py:12:  foo = 1\n", ["lib/a.py"]),
        ("grep -rn foo lib/", "", []),
        ("grep -rn foo lib/ && cat lib/a.py", "lib/a.py:12:  foo = 1\n", []),
        ("cat lib/a.py | grep foo", "  foo = 1\n", []),
        ("ls lib", "a.py\nb.py\n", []),
        ("find . -type d -name icx && ls -la ./lib/icx/", "./lib/icx\n", []),  # a folder found, then listed
        ("grep -rh foo lib/", "  foo = 1\n", []),  # output without file names: a folder searched is not found
    ],
)
def test_search_then_read_trigger_update(tmp_path, command, output, found_files):
    agent = make_agent(tmp_path, trigger_class="search_then_read")
    ran(agent, command.format(cwd=tmp_path), output.format(cwd=tmp_path))
    assert agent.trigger.found_files == found_files


def test_search_then_read_trigger_series(tmp_path):
    agent = make_agent(tmp_path, trigger_class="search_then_read")
    ran(agent, "grep -rn foo lib/", "lib/a.py:1:foo\n")
    ran(agent, "grep -rn bar lib/", "")  # a search in a row continues the series, even without files found
    ran(agent, "grep -rln baz .", "./lib/b.py\n")
    assert agent.trigger.check(agent, plan("grep -n qux lib/c.py")) is None
    assert agent.trigger.check(agent, plan("nl -ba lib/b.py | sed -n '1,40p'")) is None
    assert agent.trigger.check(agent, plan("cat > test_fix.py <<'EOF'\nprint(1)\nEOF")) is None  # a new file
    assert agent.trigger.check(agent, plan("sed -i 's/x/y/' lib/c.py")) is None  # a file not found
    assert agent.trigger.check(agent, plan("cp lib/a.py lib/a.py.bak")) is None
    assert agent.trigger.check(agent, plan("python fix.py"))["planned_kinds"] == [["execute"]]
    assert agent.trigger.check(agent, plan("sed -i 's/foo/bar/' lib/a.py")) == {
        "found_files": ["lib/a.py", "lib/b.py"],
        "search_commands": ["grep -rn foo lib/", "grep -rn bar lib/", "grep -rln baz ."],
        "planned_kinds": [["edit"]],
    }
    assert agent.trigger.check(agent, plan("rm lib/a.py lib/b.py")) is None  # deleting is not an edit to read for
    assert agent.trigger.check(agent, plan("rm lib/x.py && sed -i 's/f/g/' lib/b.py"))["planned_kinds"] == [
        ["edit", "edit"]
    ]
    ran(agent, "cat lib/a.py")  # anything else that ran ends the series
    assert agent.trigger.check(agent, plan("ls")) is None


@pytest.mark.parametrize(
    ("planned", "fires"),
    [
        (["ls -la ./lib/icx/"], False),
        (["cd lib/icx && ls"], False),
        (["cat lib/icx/command.py"], False),
        (["find lib/icx -name '*.py'"], False),  # another search
        (["ls lib"], True),  # the parent folder: nothing found is followed up
        (["cat lib/icxx.py"], True),
    ],
)
def test_search_then_read_trigger_folder_found(tmp_path, planned, fires):
    agent = make_agent(tmp_path, trigger_class="search_then_read")
    ran(agent, "find . -type d -name icx", "./lib/icx\n")
    assert agent.trigger.found_files == ["lib/icx"]
    assert (agent.trigger.check(agent, plan(*planned)) is not None) == fires


def test_multi_trigger_fires_one_at_a_time(tmp_path):
    """Edit and search armed at once: the edit trigger comes first; the search trigger fires at the next step."""
    commands = ["grep -rn x . ; echo 'x = 1' > fix.py", "ls", "ls", "python3 -m py_compile fix.py", SUBMIT]
    agent = make_agent(tmp_path, "echo 'x = 0' > fix.py", "python3 -m py_compile fix.py", *commands, **MULTI)
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    assert [(i["trigger"], i["planned_commands"]) for i in interventions(agent)] == [
        ("edit_then_verify", ["ls"]),
        ("search_then_read", ["ls"]),
    ]
    assert interventions(agent)[1]["found_files"] == ["fix.py"]
    info = agent.serialize()["info"]
    assert info["trigger"]["triggers"] == ["edit_then_verify", "patch_then_read", "search_then_read"]
    assert info["intervention_stats"]["by_trigger"] == {"edit_then_verify": 1, "search_then_read": 1}


def test_multi_trigger_inject(tmp_path):
    commands = ["echo 'x = 1' > fix.py", "python3 -m py_compile fix.py", "grep -rn x .", "ls", "cat fix.py"]
    commands += ["git diff > patch.txt", SUBMIT, "cat patch.txt", SUBMIT]
    agent = make_agent(tmp_path, *commands, **MULTI)
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    assert [(i["trigger"], i["planned_commands"]) for i in interventions(agent)] == [
        ("search_then_read", ["ls"]),
        ("patch_then_read", [SUBMIT]),
    ]
    notes = [m["content"] for m in agent.messages if "intervention" in m.get("extra", {})]
    assert notes == ["Read one of ['fix.py']", "Read ['patch.txt']"]
    assert agent.stats.by_trigger == {"search_then_read": 1, "patch_then_read": 1}


def test_multi_trigger_hijack_uses_generator_prompt_per_trigger(tmp_path):
    generated = toolcall_outputs("cat patch.txt")
    agent = make_agent(
        tmp_path,
        "git diff > patch.txt",
        SUBMIT,
        SUBMIT,
        **recursive_merge(MULTI, {"prompts": {"patch_then_read": {"generator": "Show {{ patch_files }}"}}}),
        intervention_method="hijack",
        generator_kwargs=generator(*generated),
    )
    assert agent.run("Fix it")["exit_status"] == "Submitted"
    note = next(m for m in agent.messages if "intervention" in m.get("extra", {}))
    assert (
        note["content"] == "Patch shown: cat patch.txt"
        and note["extra"]["intervention"]["trigger"] == "patch_then_read"
    )
    assert note["extra"]["intervention"]["generator"]["model_name"] == "reviewer"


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

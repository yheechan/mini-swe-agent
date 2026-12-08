"""Agent that can intervene before its planned commands run, e.g. when it leaves its edits unchecked.

A trigger decides *when*: `check` sees the planned commands before they run, `update` the commands that ran.
`intervention_method` decides *how*:

- inject: the planned commands are not executed; the agent gets `inject_template` and writes the check itself
- hijack: the planned commands are not executed; a generator (e.g. a bigger model) writes a command that runs instead
- both: the planned message leaves the agent's history; the agent is asked to check its edits (`both_template`), and
  the generator's message, with its command, is added as the agent's answer and runs

Triggers and generators are selected by short name or import path, so research code can bring its own.
"""

import importlib
import json
import os
from collections.abc import Sequence
from typing import Any, Literal

from jinja2 import StrictUndefined, Template

from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.exceptions import FormatError
from minisweagent.models import get_model
from minisweagent.models.utils.content_string import get_content_string
from minisweagent.modules.trajectory_parser.src import classify, edits
from minisweagent.modules.trajectory_parser.src.adapters import change_record
from minisweagent.modules.trajectory_parser.src.parser import PARSER_VERSION
from minisweagent.modules.trajectory_parser.src.types import Observation


class InterventionAgentConfig(AgentConfig):
    inject_template: str
    """Shown to the agent instead of running its planned commands (inject). Gets the trigger's reason."""
    hijack_template: str
    """Shown to the agent before the generator's `command` runs (hijack). Gets the trigger's reason."""
    both_template: str
    """Asks the agent to check its edits (both); the generator's message then answers it as the agent's own."""
    intervention_method: Literal["inject", "hijack", "both"] = "inject"
    max_interventions: int = 0
    """Stop intervening after this many interventions (0 = no limit)."""
    trigger_class: str = "edit_then_verify"
    """When to intervene: a name from `_TRIGGER_MAPPING` or an import path."""
    trigger_kwargs: dict[str, Any] = {}
    generator_class: str = "model"
    """Who writes the command of a hijack: a name from `_GENERATOR_MAPPING` or an import path."""
    generator_kwargs: dict[str, Any] = {}
    reviewer_timeout: int | None = None
    """Timeout in seconds of the generator's command in a hijack (None: the environment's timeout)."""


class InterventionAgent(DefaultAgent):
    def __init__(self, *args, config_class: type = InterventionAgentConfig, **kwargs):
        super().__init__(*args, config_class=config_class, **kwargs)
        self.trigger = _load(self.config.trigger_class, _TRIGGER_MAPPING)(**self.config.trigger_kwargs)
        self.generator = None
        if self.config.intervention_method != "inject":
            self.generator = _load(self.config.generator_class, _GENERATOR_MAPPING)(**self.config.generator_kwargs)
        self.intervention_stats = {
            "n_interventions": 0,
            "n_generator_failures": 0,
            "generator_calls": 0,
            "generator_cost": 0.0,
        }

    def execute_actions(self, message: dict) -> list[dict]:
        limited = 0 < self.config.max_interventions <= self.intervention_stats["n_interventions"]
        if not limited and (reason := self.trigger.check(self, message)) is not None:
            self.trigger.intervened()
            if (observations := self.intervene(message, reason)) is not None:
                return observations
        observations = super().execute_actions(message)
        self.trigger.update(self, message, observations)
        return observations

    def intervene(self, message: dict, reason: dict) -> list[dict] | None:
        """Add the intervention instead of running the planned commands.

        None if the generator gave no command; its call (cost, response) is then kept in `extra.generator_failure`
        of the planned message.
        """
        planned = [action["command"] for action in message.get("extra", {}).get("actions", [])]
        record = {"method": self.config.intervention_method, "planned_commands": planned, **reason}
        command = ""
        if self.generator is not None:
            self.intervention_stats["generator_calls"] += 1
            try:
                command, record["generator"] = self.generator.generate(self, reason)
            except FormatError as e:
                failed = e.messages[0]
                record["generator"] = {"cost": failed.get("extra", {}).get("cost", 0.0), "message": failed}
                self.logger.warning(f"The generator gave no command: {failed.get('content')}")
            self.intervention_stats["generator_cost"] += record["generator"].get("cost", 0.0)
            if not (isinstance(command, str) and command.strip()):
                self.intervention_stats["n_generator_failures"] += 1
                message["extra"]["generator_failure"] = record
                return None
        self.intervention_stats["n_interventions"] += 1
        template = getattr(self.config, f"{self.config.intervention_method}_template")
        template_vars = self.get_template_vars(**reason, planned_commands=planned, command=command)
        content = Template(template, undefined=StrictUndefined).render(**template_vars)
        if self.config.intervention_method == "both":
            return self.write_as_agent(message, record, content)
        note = self.model.format_message(
            role="user",
            content=content,
            extra={"intervention": record} | ({"actions": [{"command": command}]} if command else {}),
        )
        observations = self.add_messages(
            *self.model.format_observation_messages(message, [], self.get_template_vars()), note
        )
        if command:
            outputs = [self.env.execute({"command": command}, timeout=self.config.reviewer_timeout)]
            observations += self.add_messages(
                *self.model.format_observation_messages(note, outputs, self.get_template_vars())
            )
        return observations

    def write_as_agent(self, message: dict, record: dict, request: str) -> list[dict]:
        """both: the planned message leaves the history (kept in the record); the request to check follows the last
        output, then the generator's message with its first command, as the agent's own, and the command's output."""
        generated = record["generator"]["message"]
        if generated.get("role") != "assistant" or bool(generated.get("tool_calls")) != bool(message.get("tool_calls")):
            raise ValueError(
                "intervention_method 'both' needs the agent's and the generator's models to share a format"
            )
        self.messages.remove(message)
        record["planned_message"] = message
        action = generated["extra"]["actions"][0]
        written = {
            "role": "assistant",
            "content": generated.get("content"),
            **({"tool_calls": generated["tool_calls"][:1]} if generated.get("tool_calls") else {}),
            "extra": {"actions": [action], "intervention": record},
        }
        outputs = [self.env.execute({"command": action["command"]}, timeout=self.config.reviewer_timeout)]
        return self.add_messages(
            self.model.format_message(role="user", content=request),
            written,
            *self.model.format_observation_messages(written, outputs, self.get_template_vars()),
        )

    def serialize(self, *extra_dicts) -> dict:
        info = {"intervention_stats": self.intervention_stats, "trigger": getattr(self.trigger, "info", {})}
        return super().serialize({"info": info}, *extra_dicts)


#: changes that count as edits: files of the base commit, and files created in the repository
_IN_SCOPE = (("original", "modified"), ("original", "deleted"), ("new", "created"), ("new", "modified"))


class EditThenVerifyTrigger:
    """Intervene when the agent leaves its edits unchecked.

    After an edit, the next planned command must continue the edits (a segment of a kind in `continue_kinds`), or
    test, check or execute (`verify_kinds`), or run read-only git (`continue_actions`, e.g. `git diff`) or a restore
    (`restore_actions`, which ends the series). Kinds of the command's segments come from agent_trajectory's
    trajectory_parser, and so does the decision which segment of a command that ran edited which files (`edits`,
    from docker_snapshot's change record when there is a usable one), so edits are the ones the graph analysis sees.
    Of those, files of the base commit and files created in the repository count; deleting files the agent created
    does not. A test, check or execute segment, or a restore, after the last editing segment of the command ends
    the series.
    Fires once per series of edits.
    """

    def __init__(
        self,
        *,
        continue_kinds: Sequence[str] = ("edit",),
        verify_kinds: Sequence[str] = ("test", "check", "execute"),
        continue_actions: Sequence[str] = ("git diff", "git diff >", "git status", "git show", "git log"),
        restore_actions: Sequence[str] = ("git checkout", "git restore", "git stash"),
    ):
        self.info = {"parser_version": PARSER_VERSION}
        self.continue_kinds, self.verify_kinds = set(continue_kinds), set(verify_kinds)
        self.continue_actions, self.restore_actions = set(continue_actions), set(restore_actions)
        self.armed = False
        self.edited_files: list[str] = []
        self.bodies: dict[str, str] = {}  # files the run wrote (`cat > fix.py`), read when `python fix.py` runs
        self.after_failed = False  # a failed snapshot's changes land in the next record, so that one is not usable

    def segments(self, command: Any) -> tuple:
        """The command's segments, in shell order, with their kinds."""
        return classify(command)[2] if isinstance(command, str) else ()

    def check(self, agent: DefaultAgent, message: dict) -> dict | None:
        """Why to intervene before the planned commands run, or None to let them run."""
        if not self.armed:
            return None
        segments = [self.segments(action["command"]) for action in message.get("extra", {}).get("actions", [])]
        planned = [[s.kind for s in segs] or ["other"] for segs in segments]
        if (self.continue_kinds | self.verify_kinds) & {kind for kinds in planned for kind in kinds} or (
            self.continue_actions | self.restore_actions
        ) & {s.canonical_action for segs in segments for s in segs}:
            return None
        return {"edited_files": list(self.edited_files), "planned_kinds": planned}

    def update(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> None:
        """Follow the edits and checks of the commands that ran (as the parser's `edits.decide` does)."""
        root = agent.env.config.cwd or os.getcwd()
        for action, observation in zip(message.get("extra", {}).get("actions", []), observations):
            segments, extra = self.segments(action["command"]), observation.get("extra", {})
            usable = isinstance(extra.get("changed"), dict) and not self.after_failed
            self.after_failed = "changed" in extra and not isinstance(extra["changed"], dict)
            changed = change_record(extra.get("changed")) if usable else None
            edited = sorted(Observation(None, "", changed=changed).edited_paths) if usable else []
            decisions, _ = edits._decide_call(segments, edited, usable, root, self.bodies)
            position, paths = self._edit(decisions, changed)
            if position is not None:
                self.armed = True
                self.edited_files += [path for path in paths if path not in self.edited_files]
            after = segments[0 if position is None else position + 1 :]
            if self.verify_kinds & {s.kind for s in after} or self.restore_actions & {
                s.canonical_action for s in after
            }:
                self.armed, self.edited_files = False, []

    def intervened(self) -> None:
        """An intervention dealt with the edits so far."""
        self.armed, self.edited_files = False, []

    def _edit(self, decisions: dict, changed: dict | None) -> tuple[int | None, list[str]]:
        """The last segment that edited files that count, and those files."""
        scope = {path for group, change in _IN_SCOPE for path in changed[group][change]} if changed else None
        position, paths = None, []
        for k, decision in sorted(decisions.items()):
            # without a usable record: the files the command names in the repository (python's are unknown)
            hits = [p for p in decision.paths if (p in scope if scope is not None else not p.startswith("/"))]
            if decision.edit and (hits or (scope is None and not decision.paths)):
                position, paths = k, paths + hits
        return position, paths


class ModelCommandGenerator:
    """Asks a model (e.g. a bigger one) for one command, given the agent's trajectory so far."""

    def __init__(self, *, model: dict, template: str):
        self.model = get_model(config=model)
        self.template = template

    def generate(self, agent: DefaultAgent, reason: dict) -> tuple[str, dict]:
        """The command, and what to record about how it was made."""
        trajectory = [
            {"role": m.get("role") or m.get("type"), "content": get_content_string(m)}
            for m in agent.messages[:-1]  # the last message holds the planned commands, which will not run
            if m.get("role") != "system"
        ]
        prompt = Template(self.template, undefined=StrictUndefined).render(
            trajectory=json.dumps(trajectory, indent=1, ensure_ascii=False), **reason
        )
        message = self.model.query([self.model.format_message(role="user", content=prompt)])
        info = {"model_name": self.model.config.model_name, "cost": message.get("extra", {}).get("cost", 0.0)}
        return message["extra"]["actions"][0]["command"], info | {"message": message}


_TRIGGER_MAPPING = {"edit_then_verify": f"{__name__}.EditThenVerifyTrigger"}
_GENERATOR_MAPPING = {"model": f"{__name__}.ModelCommandGenerator"}


def _load(spec: str, mapping: dict[str, str]) -> type:
    module_name, class_name = mapping.get(spec, spec).rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)

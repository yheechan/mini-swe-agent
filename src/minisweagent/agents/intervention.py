"""Agent that can intervene before its planned commands run, e.g. when it leaves its edits unchecked.

A trigger decides *when*: `check` sees the planned commands before they run, `update` the commands that ran.
`intervention_method` decides *how*:

- inject: the planned commands are not executed; the agent gets `inject_template` and writes the check itself
- hijack: the planned commands are not executed; a generator (e.g. a bigger model) writes a command that runs instead
- both: the planned message leaves the agent's history; the agent is asked to check its edits (`both_template`), and
  the generator's message, with its command, is added as the agent's answer and runs

Triggers (`edit_then_verify`; `patch_then_read`, `search_then_read`; `multi` for several at once) and generators
are selected by short name or import path, so research code can bring its own.
"""

import importlib
import json
import os
import re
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
    templates: dict[str, dict[str, str]] = {}
    """Per trigger of a `multi` trigger, e.g. {"patch_then_read": {"inject": ..., "hijack": ..., "both": ...}};
    a trigger or method without one uses the `<method>_template` above."""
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
        if not limited and hasattr(self.trigger, "check_after"):
            if (reason := self.trigger.check_after(self, message, observations)) is not None:
                return self.undo(message, observations, reason)
        self.trigger.update(self, message, observations)
        return observations

    def undo(self, message: dict, observations: list[dict], reason: dict) -> list[dict]:
        """The trigger undid the step that ran (`check_after`): its outputs leave the history (kept in the record)
        and the agent intervenes as if the step had not run."""
        del self.messages[len(self.messages) - len(observations) :]
        self.trigger.intervened()
        reason = reason | {"undone_observations": observations}
        if (added := self.intervene(message, reason)) is not None:
            return added
        return self.add_messages(*self.model.format_observation_messages(message, [], self.get_template_vars()))

    def _follow(self, message: dict, observations: list[dict]) -> None:
        """Let a trigger that asks for it (`follows_interventions`) see the generator's command that ran."""
        if getattr(self.trigger, "follows_interventions", False):
            self.trigger.update(self, message, observations)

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
        if "trigger" in reason:
            by_trigger = self.intervention_stats.setdefault("by_trigger", {})
            by_trigger[reason["trigger"]] = by_trigger.get(reason["trigger"], 0) + 1
        method = self.config.intervention_method
        template = self.config.templates.get(reason.get("trigger"), {}).get(method) or getattr(
            self.config, f"{method}_template"
        )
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
            outputs = self.add_messages(
                *self.model.format_observation_messages(note, outputs, self.get_template_vars())
            )
            self._follow(note, outputs)
            observations += outputs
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
        added = self.add_messages(
            self.model.format_message(role="user", content=request),
            written,
            *self.model.format_observation_messages(written, outputs, self.get_template_vars()),
        )
        self._follow(written, added[2:])
        return added

    def serialize(self, *extra_dicts) -> dict:
        info = {"intervention_stats": self.intervention_stats, "trigger": getattr(self.trigger, "info", {})}
        return super().serialize({"info": info}, *extra_dicts)


#: changes that count as edits: files of the base commit, and files created in the repository
_IN_SCOPE = (("original", "modified"), ("original", "deleted"), ("new", "created"), ("new", "modified"))
#: backup copies (`cp a.py a.py.bak`): writing them is not an edit
_BACKUP = re.compile(r"\.(?:backup|bak|orig)$")


class ParsedTrigger:
    """Base of the triggers that follow the commands that ran with the parser's decisions, as `edits.decide` does."""

    def __init__(self):
        self.info = {"parser_version": PARSER_VERSION}
        self.bodies: dict[str, str] = {}  # files the run wrote (`cat > fix.py`), read when `python fix.py` runs
        self.after_failed = False  # a failed snapshot's changes land in the next record, so that one is not usable

    def segments(self, command: Any) -> tuple:
        """The command's segments, in shell order, with their kinds."""
        return classify(command)[2] if isinstance(command, str) else ()

    def planned(self, message: dict) -> list[tuple]:
        """The segments of each planned command."""
        return [self.segments(action["command"]) for action in message.get("extra", {}).get("actions", [])]

    def calls(self, agent: DefaultAgent, message: dict, observations: list[dict]):
        """Per command that ran: its segments, the parser's decisions, its change record (or None), its observation."""
        root = agent.env.config.cwd or os.getcwd()
        for action, observation in zip(message.get("extra", {}).get("actions", []), observations):
            segments, extra = self.segments(action["command"]), observation.get("extra", {})
            usable = isinstance(extra.get("changed"), dict) and not self.after_failed
            self.after_failed = "changed" in extra and not isinstance(extra["changed"], dict)
            changed = change_record(extra.get("changed")) if usable else None
            edited = sorted(Observation(None, "", changed=changed).edited_paths) if usable else []
            decisions, _ = edits._decide_call(segments, edited, usable, root, self.bodies)
            yield segments, decisions, changed, observation

    def _edit(self, decisions: dict, changed: dict | None) -> tuple[int | None, list[str]]:
        """The last segment that edited files that count (not backups), and those files."""
        scope = {path for group, change in _IN_SCOPE for path in changed[group][change]} if changed else None
        position, paths = None, []
        for k, decision in sorted(decisions.items()):
            # without a usable record: the files the command names in the repository (python's are unknown)
            hits = [
                p
                for p in decision.paths
                if (p in scope if scope is not None else not p.startswith("/")) and not _BACKUP.search(p)
            ]
            if decision.edit and (hits or (scope is None and not decision.paths)):
                position, paths = k, paths + hits
        return position, paths


def _relative(path: str, root: str) -> str:
    """A path as the parser names files: relative to the repository root, without `./` or a trailing `/`."""
    path = path.strip("'\"").rstrip("/") or path
    if path.startswith(root.rstrip("/") + "/"):
        path = path[len(root.rstrip("/")) + 1 :]
    while path.startswith("./"):
        path = path[2:]
    return path


def _read_paths(segments, root: str) -> set[str]:
    """The files that read segments read."""
    return {_relative(p, root) for s in segments if s.kind == "read" for p in s.arguments.get("path", ())}


class EditThenVerifyTrigger(ParsedTrigger):
    """Intervene when the agent leaves its edits unchecked.

    After an edit, the next planned command must continue the edits (a segment of a kind in `continue_kinds`), or
    test, check or execute (`verify_kinds`), or run read-only git (`continue_actions`, e.g. `git diff`) or a restore
    (`restore_actions`, which ends the series). Kinds of the command's segments come from agent_trajectory's
    trajectory_parser, and so does the decision which segment of a command that ran edited which files (`edits`,
    from docker_snapshot's change record when there is a usable one), so edits are the ones the graph analysis sees.
    Of those, files of the base commit and files created in the repository count; deleting files the agent created
    does not. A test, check or execute segment, or a restore, after the last editing segment of the command ends
    the series. With `continue_edited_reads`, reading an edited file (a read, or a search in it, e.g. `grep -A3`)
    also continues the series, so the trigger fires when the agent moves on without checking.
    Fires once per series of edits.
    """

    def __init__(
        self,
        *,
        continue_edited_reads: bool = False,
        continue_kinds: Sequence[str] = ("edit",),
        verify_kinds: Sequence[str] = ("test", "check", "execute"),
        continue_actions: Sequence[str] = ("git diff", "git diff >", "git status", "git show", "git log"),
        restore_actions: Sequence[str] = ("git checkout", "git restore", "git stash"),
    ):
        super().__init__()
        self.continue_edited_reads = continue_edited_reads
        self.continue_kinds, self.verify_kinds = set(continue_kinds), set(verify_kinds)
        self.continue_actions, self.restore_actions = set(continue_actions), set(restore_actions)
        self.armed = False
        self.edited_files: list[str] = []

    def check(self, agent: DefaultAgent, message: dict) -> dict | None:
        """Why to intervene before the planned commands run, or None to let them run."""
        if not self.armed:
            return None
        segments = self.planned(message)
        planned = [[s.kind for s in segs] or ["other"] for segs in segments]
        if (self.continue_kinds | self.verify_kinds) & {kind for kinds in planned for kind in kinds} or (
            self.continue_actions | self.restore_actions
        ) & {s.canonical_action for segs in segments for s in segs}:
            return None
        if self.continue_edited_reads and self._reads_edited([s for segs in segments for s in segs], agent):
            return None
        return {"edited_files": list(self.edited_files), "planned_kinds": planned}

    def _reads_edited(self, segments, agent: DefaultAgent) -> bool:
        """Whether a read or search segment reads one of the edited files (or its backup, `a.py.bak`)."""
        root = agent.env.config.cwd or os.getcwd()
        paths = {
            _relative(p, root) for s in segments if s.kind in ("read", "search") for p in s.arguments.get("path", ())
        }
        return bool({_BACKUP.sub("", p) for p in paths} & set(self.edited_files))

    def update(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> None:
        """Follow the edits and checks of the commands that ran (as the parser's `edits.decide` does)."""
        for segments, decisions, changed, _ in self.calls(agent, message, observations):
            position, paths = self._edit(decisions, changed)
            if position is not None:
                self.armed = True
                self.edited_files += [path for path in dict.fromkeys(paths) if path not in self.edited_files]
            after = segments[0 if position is None else position + 1 :]
            if self.verify_kinds & {s.kind for s in after} or self.restore_actions & {
                s.canonical_action for s in after
            }:
                self.armed, self.edited_files = False, []

    def intervened(self) -> None:
        """An intervention dealt with the edits so far."""
        self.armed, self.edited_files = False, []


class PatchThenReadTrigger(ParsedTrigger):
    """Intervene when the agent submits a patch file (`git diff > patch.txt`) it wrote and has not read since.

    Only a planned submit fires, so the agent's work before it (edits, `git diff`, ...) is never blocked. Reading the
    patch file disarms; so does an edit, which makes the patch stale; a new write of the patch file arms again.
    Fires once per write.
    """

    def __init__(self):
        super().__init__()
        self.patch_files: list[str] = []

    def check(self, agent: DefaultAgent, message: dict) -> dict | None:
        if not self.patch_files:
            return None
        segments = self.planned(message)
        if "submit" not in {s.kind for segs in segments for s in segs}:
            return None
        return {
            "patch_files": list(self.patch_files),
            "planned_kinds": [[s.kind for s in segs] or ["other"] for segs in segments],
        }

    def update(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> None:
        root = agent.env.config.cwd or os.getcwd()
        for segments, decisions, changed, _ in self.calls(agent, message, observations):
            edit = self._edit(decisions, changed)[0]
            for k, segment in enumerate(segments):
                if (decision := decisions.get(k)) is not None and decision.patch_paths:
                    self.patch_files = [_relative(p, root) for p in decision.patch_paths]
                elif k == edit or _read_paths([segment], root) & set(self.patch_files):
                    self.patch_files = []

    def intervened(self) -> None:
        self.patch_files = []


#: a file named at the start of a search's output line: `path:12:text`, `path:text`, or `path` alone (grep -l, find)
_FOUND_FILE = re.compile(r"^(?:\./)*(/?[\w@+.\-]+(?:/[\w@+.\-]+)*)(?::\d+[:\-]|:|$)", re.MULTILINE)
#: grep/rg flags that print the lines around each match: such a search shows the files it found
_CONTEXT_FLAGS = {"-A", "-B", "-C", "--context", "--after-context", "--before-context"}


class SearchThenReadTrigger(ParsedTrigger):
    """Intervene when the agent searched (grep, find, ...) and next neither searches again nor reads a file found.

    Files found are those its output names (or, for a search in named files, those files, when there is output).
    Searches in a row form a series whose files found add up; a search that names no files does not start one.
    A search that shows the files it found (context lines, `-A/-B/-C`, or a search in named files) reads them, so
    it ends the series, as following a file found up does: any command but an edit that names a file found or a path
    inside one (`cat`, `ls` of a folder found). A planned edit intervenes only if it writes a file found; one that
    creates a new file, edits another file, deletes files (`rm`) or writes unknown files (`python fix.py`) does not.
    Fires once per series.
    """

    def __init__(self, *, max_found: int = 20):
        super().__init__()
        self.max_found = max_found
        self.found_files: list[str] = []
        self.search_commands: list[str] = []

    def found(self, segments, output: str, root: str) -> tuple[list[str], bool]:
        """The files a search found, and whether it showed them (context lines, or a search in named files)."""
        searches = [s for s in segments if s.kind == "search"]
        raw = [p for s in searches for p in s.arguments.get("path", ())]
        args = [_relative(p, root) for p in raw]
        files = [_relative(m[1], root) for m in _FOUND_FILE.finditer(output)]
        files = [p for p in files if "/" in p or re.search(r"\.\w+$", p)]
        if not files and output.strip():
            files = [_relative(p, root) for p in raw if p.strip("'\"") not in ("", ".") and not p.endswith("/")]
        files = list(dict.fromkeys(files))
        context = any(flag.split("=")[0] in _CONTEXT_FLAGS for s in searches for flag in s.flags)
        return files, bool(files) and (context or set(files) <= set(args))

    def check(self, agent: DefaultAgent, message: dict) -> dict | None:
        if not self.found_files:
            return None
        segments = self.planned(message)
        flat = [s for segs in segments for s in segs]
        root = agent.env.config.cwd or os.getcwd()
        if "search" in {s.kind for s in flat} or self._follows(flat, root):
            return None
        writes = {
            _relative(p, root)
            for s in flat
            if s.kind == "edit" and s.canonical_action != "rm"
            for p in edits.named_writes(s)
        }
        if any(s.kind == "edit" for s in flat) and not writes & set(self.found_files):
            return None
        return {
            "found_files": self.found_files[: self.max_found],
            "search_commands": list(self.search_commands),
            "planned_kinds": [[s.kind for s in segs] or ["other"] for segs in segments],
        }

    def _follows(self, segments, root: str, found: list[str] | None = None) -> bool:
        """Whether a segment other than an edit names a file found, or a path inside one (`ls` of a folder found)."""
        found = self.found_files if found is None else found
        paths = {_relative(p, root) for s in segments if s.kind != "edit" for p in s.arguments.get("path", ())}
        return any(p == f or p.startswith(f + "/") for p in paths for f in found)

    def update(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> None:
        root = agent.env.config.cwd or os.getcwd()
        for action, (segments, _, _, observation) in zip(
            message.get("extra", {}).get("actions", []), self.calls(agent, message, observations)
        ):
            searches = [k for k, s in enumerate(segments) if s.kind == "search"]
            if not searches:
                self.intervened()
                continue
            found, shown = self.found(segments, observation.get("extra", {}).get("raw_output") or "", root)
            if shown or self._follows(segments[searches[-1] + 1 :], root, found):
                self.intervened()
            elif found or self.found_files:
                self.found_files += [p for p in found if p not in self.found_files]
                self.search_commands.append(action["command"])

    def intervened(self) -> None:
        self.found_files, self.search_commands = [], []


class MultiTrigger:
    """Several triggers: all follow every command; the first whose check fires intervenes, and only it is disarmed.

    Each entry of `triggers` is a name or import path, or {"class": ..., "kwargs": {...}}. The reason gets the
    entry's class as `trigger`, which also picks the templates of the intervention.
    """

    def __init__(self, *, triggers: Sequence[str | dict]):
        specs = [spec if isinstance(spec, dict) else {"class": spec} for spec in triggers]
        self.triggers = {s["class"]: _load(s["class"], _TRIGGER_MAPPING)(**s.get("kwargs", {})) for s in specs}
        self.info = {"parser_version": PARSER_VERSION, "triggers": list(self.triggers)}
        self.fired = None

    def check(self, agent: DefaultAgent, message: dict) -> dict | None:
        for name, trigger in self.triggers.items():
            if (reason := trigger.check(agent, message)) is not None:
                self.fired = trigger
                return {"trigger": name, **reason}
        return None

    def update(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> None:
        for trigger in self.triggers.values():
            trigger.update(agent, message, observations)

    def intervened(self) -> None:
        self.fired.intervened()


class ModelCommandGenerator:
    """Asks a model (e.g. a bigger one) for one command, given the agent's trajectory so far.

    `templates` holds the prompt per trigger of a `multi` trigger; others use `template`.
    """

    def __init__(self, *, model: dict, template: str, templates: dict[str, str] | None = None):
        self.model = get_model(config=model)
        self.template = template
        self.templates = templates or {}

    def generate(self, agent: DefaultAgent, reason: dict) -> tuple[str, dict]:
        """The command, and what to record about how it was made."""
        trajectory = [
            {"role": m.get("role") or m.get("type"), "content": get_content_string(m)}
            for m in agent.messages[:-1]  # the last message holds the planned commands, which will not run
            if m.get("role") != "system"
        ]
        template = self.templates.get(reason.get("trigger"), self.template)
        prompt = Template(template, undefined=StrictUndefined).render(
            trajectory=json.dumps(trajectory, indent=1, ensure_ascii=False), **reason
        )
        message = self.model.query([self.model.format_message(role="user", content=prompt)])
        info = {"model_name": self.model.config.model_name, "cost": message.get("extra", {}).get("cost", 0.0)}
        return message["extra"]["actions"][0]["command"], info | {"message": message}


_TRIGGER_MAPPING = {
    "edit_then_verify": f"{__name__}.EditThenVerifyTrigger",
    "patch_then_read": f"{__name__}.PatchThenReadTrigger",
    "search_then_read": f"{__name__}.SearchThenReadTrigger",
    "multi": f"{__name__}.MultiTrigger",
    "surprisal": "minisweagent.steering.trigger.SurprisalTrigger",
}
_GENERATOR_MAPPING = {"model": f"{__name__}.ModelCommandGenerator"}


def _load(spec: str, mapping: dict[str, str]) -> type:
    module_name, class_name = mapping.get(spec, spec).rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)

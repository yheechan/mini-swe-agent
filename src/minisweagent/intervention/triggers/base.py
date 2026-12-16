"""The trigger interface, and the parser plumbing the triggers share.

A trigger decides *when* to intervene. The agent calls its hooks in this order, for each step:
`check` before the planned commands run; if it gives no reason, the commands run, then `check_after` (a reason to
undo the step), then `update`. `intervened` follows every intervention, `follow` every generator command that ran.
"""

import os
import re
from typing import Any

from minisweagent.agents.default import DefaultAgent
from minisweagent.modules.trajectory_parser.src import classify, edits
from minisweagent.modules.trajectory_parser.src.adapters import change_record
from minisweagent.modules.trajectory_parser.src.parser import PARSER_VERSION
from minisweagent.modules.trajectory_parser.src.types import Observation


class Trigger:
    name: str = ""
    """Its name in the config (`trigger_class`, or an entry of `multi`): the key of its prompts. Set when loaded."""
    follows_interventions: bool = False
    """Whether `update` also sees the generator's commands that ran (hijack, both)."""

    def __init__(self):
        self.info: dict = {}
        """Saved as `info.trigger`."""

    def check(self, agent: DefaultAgent, message: dict) -> dict | None:
        """Before the planned commands run: why to intervene (also the prompts' variables), or None to run them."""
        return None

    def check_after(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> dict | None:
        """After they ran: why to undo the step and intervene instead, or None to keep it."""
        return None

    def update(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> None:
        """A step that ran (not undone)."""

    def follow(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> None:
        """The generator's command that ran, in `message`."""
        if self.follows_interventions:
            self.update(agent, message, observations)

    def intervened(self) -> None:
        """An intervention happened (after `check` or `check_after` gave a reason)."""


#: changes that count as edits: files of the base commit, and files created in the repository
_IN_SCOPE = (("original", "modified"), ("original", "deleted"), ("new", "created"), ("new", "modified"))
#: backup copies (`cp a.py a.py.bak`): writing them is not an edit
_BACKUP = re.compile(r"\.(?:backup|bak|orig)$")


class ParsedTrigger(Trigger):
    """Base of the triggers that follow the commands that ran with the parser's decisions, as `edits.decide` does."""

    def __init__(self):
        super().__init__()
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

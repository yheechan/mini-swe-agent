"""The pilot's fixed trigger points: unchecked edits, an unread patch at submit, a search not followed up."""

import os
import re
from collections.abc import Sequence

from minisweagent.agents.default import DefaultAgent
from minisweagent.intervention.triggers.base import _BACKUP, ParsedTrigger, _read_paths, _relative
from minisweagent.modules.trajectory_parser.src import edits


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

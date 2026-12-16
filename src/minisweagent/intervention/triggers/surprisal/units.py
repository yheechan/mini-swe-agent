"""A step's units: the segments of its commands, parsed as the reference runs were.

The study parsed a run in three passes (agent_trajectory's trajectory_parser): `classify` splits a command into
segments, the edit decisions (`edits`) mark which segment edited or wrote the submission patch, and no-op segments
(`cd` to the root, a lone fixed `echo`) are dropped. A unit's symbol is what the `atropos_kind` one-hot encodes
(sfg_constructor's `kind_symbol`), its text what fastText embeds (trajectory_embedder's `atropos_text`).
"""

from dataclasses import dataclass, replace

from minisweagent.modules.sfg_constructor.src.trajectories import kind_symbol
from minisweagent.modules.trajectory_embedder.src.cli import atropos_text
from minisweagent.modules.trajectory_parser.src import edits, noop
from minisweagent.modules.trajectory_parser.src.adapters import _make_call
from minisweagent.modules.trajectory_parser.src.types import to_jsonable

#: actions whose edits are only known from the change record (`python fix.py`)
_SCRIPT_ACTIONS = frozenset({"python", "python >", "python >>", "node", "bash", "sh"})


@dataclass(frozen=True)
class Unit:
    call: int
    """Index of the command in the step."""
    segment: int
    """Index of the segment in the command, once no-op segments are dropped."""
    action: str
    """The parser's action (`sed -n`, `python`)."""
    symbol: str
    """The kind, corrected by the edit decisions: `edit` for every edit, `patch` for every write of the patch file."""
    text: str
    """What fastText embeds."""
    may_change: bool
    """Whether the symbol could differ once the change record is known (scripts, redirections)."""


class UnitExtractor:
    def __init__(self, source: str = "atropos_kind"):
        self.source = source

    def units(self, call: int, command, decisions: dict | None = None) -> list[Unit]:
        """The units of one command. Without `decisions` (before it runs) no segment counts as an edit or patch
        write, so the symbol is the kind."""
        if not isinstance(command, str):
            return []
        parsed = _make_call({"function": "bash", "arguments": {"command": command}})
        decided = tuple(
            edits._with(segment, (decisions or {}).get(k, edits.NOT_AN_EDIT))
            for k, segment in enumerate(parsed.segments)
        )
        kept = noop._drop_from_call(replace(parsed, segments=decided))[0].segments
        return [self._unit(call, k, segment) for k, segment in enumerate(kept)]

    def _unit(self, call: int, k: int, segment) -> Unit:
        data = to_jsonable(segment)
        may_change = segment.kind in ("execute", "edit") or segment.action in _SCRIPT_ACTIONS
        return Unit(
            call=call,
            segment=k,
            action=segment.action,
            symbol=kind_symbol(data),
            text=atropos_text(data, self.source),
            may_change=may_change or bool(edits.named_writes(segment)),
        )

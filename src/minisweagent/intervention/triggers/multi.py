from collections.abc import Sequence

from minisweagent.agents.default import DefaultAgent
from minisweagent.intervention.registry import load_trigger
from minisweagent.intervention.triggers.base import Trigger
from minisweagent.modules.trajectory_parser.src.parser import PARSER_VERSION


class MultiTrigger(Trigger):
    """Several triggers: all follow every command; the first whose check fires intervenes, and only it is disarmed.

    Each entry of `triggers` is a name or import path, or {"class": ..., "kwargs": {...}}. The reason gets the
    entry's name as `trigger`, which also picks the prompts of the intervention.
    """

    def __init__(self, *, triggers: Sequence[str | dict]):
        super().__init__()
        specs = [spec if isinstance(spec, dict) else {"class": spec} for spec in triggers]
        self.triggers = {s["class"]: load_trigger(s["class"], s.get("kwargs", {})) for s in specs}
        self.info = {"parser_version": PARSER_VERSION, "triggers": list(self.triggers)}
        self.fired: Trigger | None = None

    def check(self, agent: DefaultAgent, message: dict) -> dict | None:
        for name, trigger in self.triggers.items():
            if (reason := trigger.check(agent, message)) is not None:
                self.fired = trigger
                return {"trigger": name, **reason}
        return None

    def check_after(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> dict | None:
        for name, trigger in self.triggers.items():
            if (reason := trigger.check_after(agent, message, observations)) is not None:
                self.fired = trigger
                return {"trigger": name, **reason}
        return None

    def update(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> None:
        for trigger in self.triggers.values():
            trigger.update(agent, message, observations)

    def follow(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> None:
        for trigger in self.triggers.values():
            trigger.follow(agent, message, observations)

    def intervened(self) -> None:
        self.fired.intervened()

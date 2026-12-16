"""SurprisalTrigger: intervene when the agent's planned step is surprising under a reference graph built from a
strong model's runs, and name the kind of step the reference would take instead (design/surprisal_steering.md).

- check (before the step runs): its units, with the symbols known from the command text, are assigned to the
  reference's clusters and scored given the units that ran so far; the step fires on its units' value (default: the
  first unit's surprisal, scaled by the reference's largest, above 0.5).
- check_after (after it ran): if the first unit's symbol changed with the change record (`python fix.py` that edited
  is `edit`, `git diff > patch.txt` is `patch`), the step is scored again; if it now fires, the repository is put
  back to the checkpoint taken before the step, and the agent intervenes as if the step had not run.
- update: the units that ran, the generator's included, enter the history.
"""

import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from minisweagent.agents.default import DefaultAgent
from minisweagent.intervention.triggers.base import ParsedTrigger
from minisweagent.intervention.triggers.surprisal.assignment import ClusterAssigner
from minisweagent.intervention.triggers.surprisal.embedding import FastTextEmbedder
from minisweagent.intervention.triggers.surprisal.reference import Reference, locate
from minisweagent.intervention.triggers.surprisal.rollback import GitCheckpoint
from minisweagent.intervention.triggers.surprisal.scoring import StepScorer, When
from minisweagent.intervention.triggers.surprisal.targets import SELECTORS, TARGETS
from minisweagent.intervention.triggers.surprisal.units import Unit, UnitExtractor
from minisweagent.modules.anomaly_detector.src.markov import NOVEL


@dataclass
class What:
    history: int = 2
    """Past units the reference's next-kind distribution is taken given."""
    selector: str = "argmax"
    """`argmax`, `sample` or `topk`."""
    selector_kwargs: dict = field(default_factory=dict)
    """`seed`, `temperature` (sample); `k` (topk)."""
    targets: list[str] = field(default_factory=lambda: list(TARGETS))
    """Symbols that can be targets; `submit`, `note`, `other` are left out."""


class SurprisalTrigger(ParsedTrigger):
    follows_interventions = True
    """The generator's commands (hijack, both) also enter the history."""

    def __init__(
        self,
        *,
        reference_root: str,
        split: str,
        fasttext_model: str,
        instance_id: str = "",
        when: dict | None = None,
        what: dict | None = None,
        record_histories: tuple[int, ...] = (1, 2, 3),
        alpha: float = 1.0,
        novel_history: str = "token",
        rollback: bool = True,
        source: str = "atropos_kind",
        kinds: dict[str, dict[str, str]] | None = None,
    ):
        super().__init__()
        self.reference_root, self.split = Path(reference_root).expanduser(), Path(split).expanduser()
        self.embedder = FastTextEmbedder(fasttext_model)
        self.instance_id = instance_id
        self.when, self.what = When(**(when or {})), What(**(what or {}))
        self.histories = sorted({self.when.history, self.what.history, *record_histories})
        self.alpha, self.novel_history, self.rollback = alpha, novel_history, rollback
        self.extractor = UnitExtractor(source)
        self.selector = SELECTORS[self.what.selector](targets=self.what.targets, **self.what.selector_kwargs)
        self.kinds = kinds or {}
        self.history: list[int] = []
        """Clusters of the units that ran, in order."""
        self.step: dict | None = None
        """The planned step being decided."""
        self.scorer: StepScorer | None = None

    def _load(self, agent: DefaultAgent) -> None:
        if self.scorer is not None:
            return
        instance_id = getattr(agent, "instance_id", "") or self.instance_id
        if not instance_id:
            raise ValueError("SurprisalTrigger needs the instance id: set trigger_kwargs.instance_id in single runs")
        unit = locate(self.split, instance_id)
        self.reference = Reference.load(self.reference_root / unit)
        self.assigner = ClusterAssigner(self.reference, self.embedder)
        self.scorer = StepScorer(
            self.reference, self.when, self.histories, alpha=self.alpha, novel_history=self.novel_history
        )
        self.info |= {
            "instance_id": instance_id,
            "reference": str(self.reference.directory),
            "reference_unit": unit,
            "assignment_threshold": self.reference.config.get("assignment_threshold"),
            "merge_threshold": self.reference.config.get("merge_threshold"),
            "source": self.extractor.source,
            "fasttext_model": self.embedder.model_path,
            "when": asdict(self.when),
            "what": asdict(self.what),
            "histories": self.histories,
            "alpha": self.alpha,
            "novel_history": self.novel_history,
            "rollback": self.rollback,
            "max_surprisal": {n: scales.max for n, scales in self.scorer.scales.items()},
            "submodules": _commits(),
        }

    def _evaluate(self, units: list[Unit]) -> dict:
        assigned = self.assigner.assign(units)
        scores = self.scorer.score(self.history, [cluster for cluster, _ in assigned])
        value, fires = self.scorer.decide(scores) if units else (None, False)
        return {"units": units, "assigned": assigned, "scores": scores, "value": value, "fires": fires}

    def _record(self, step: dict) -> dict:
        """What `extra.surprisal` keeps of a step's evaluation."""
        units = [
            {
                "call": unit.call,
                "segment": unit.segment,
                "action": unit.action,
                "symbol": unit.symbol,
                "cluster": cluster,
                "similarity": round(similarity, 4),
                "scores": {n: {k: round(v, 4) for k, v in score.items()} for n, score in scores.items()},
            }
            for unit, (cluster, similarity), scores in zip(step["units"], step["assigned"], step["scores"])
        ]
        return {
            "units": units,
            "history": self.history[max(0, len(self.history) - max(self.histories)) :],
            "value": None if step["value"] is None else round(step["value"], 4),
            "cutoff": self.scorer.cutoff,
            "fires": step["fires"],
        }

    def check(self, agent: DefaultAgent, message: dict) -> dict | None:
        self._load(agent)
        actions = message.get("extra", {}).get("actions", [])
        step = self._evaluate([u for i, a in enumerate(actions) for u in self.extractor.units(i, a.get("command"))])
        message.setdefault("extra", {})["surprisal"] = {"planned": self._record(step)}
        self.step = step | {"message": message, "checkpoint": None}
        if step["fires"]:
            return self._reason(step)
        if self.rollback and step["units"] and step["units"][0].may_change:
            self.step["checkpoint"] = GitCheckpoint.take(agent.env)
        return None

    def _executed(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> list[Unit]:
        """The units of the commands that ran, with the parser's edit decisions from their change records."""
        actions = message.get("extra", {}).get("actions", [])
        return [
            unit
            for i, (_, decisions, _, _) in enumerate(self.calls(agent, message, observations))
            for unit in self.extractor.units(i, actions[i].get("command"), decisions)
        ]

    def check_after(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> dict | None:
        """Whether to undo the step that ran: its first unit's symbol changed, and the step now fires."""
        step = self.step if self.step is not None and self.step["message"] is message else None
        if step is None:
            return None
        state = dict(self.bodies), self.after_failed
        step["executed"] = self._evaluate(self._executed(agent, message, observations))
        units = step["executed"]["units"]
        if step["checkpoint"] is None or not units or units[0].symbol == step["units"][0].symbol:
            return None
        if not step["executed"]["fires"]:
            return None
        paths = GitCheckpoint.restore(agent.env, step["checkpoint"])
        self.bodies, self.after_failed = state
        message["extra"]["surprisal"]["rolled_back"] = self._record(step["executed"]) | {"paths": paths}
        return self._reason(step["executed"], rolled_back=paths)

    def update(self, agent: DefaultAgent, message: dict, observations: list[dict]) -> None:
        self._load(agent)
        step = self.step if self.step is not None and self.step["message"] is message else {}
        executed = step.get("executed") or self._evaluate(self._executed(agent, message, observations))
        message.setdefault("extra", {}).setdefault("surprisal", {})["executed"] = self._record(executed)
        self.history += [cluster for cluster, _ in executed["assigned"]]
        self.step = None

    def intervened(self) -> None:
        self.step = None

    def _reason(self, step: dict, rolled_back: list[str] | None = None) -> dict:
        """Why to intervene, and the kind to steer to; also the templates' variables."""
        by_symbol = defaultdict(float)
        for cluster, p in self.scorer.model.distribution(self.scorer.past(self.history, self.what.history)).items():
            if cluster != NOVEL:
                by_symbol[self.reference.symbols[cluster]] += p
        planned = step["units"][0].symbol
        target, chosen = self.selector.select(dict(by_symbol), planned)
        return {
            "score": round(step["value"], 4),
            "threshold": self.scorer.cutoff,
            "previous_symbol": self.reference.symbols.get(self.history[-1], "novel") if self.history else None,
            "planned_symbol": planned,
            "target": target,
            "target_probability": round(by_symbol[target], 4),
            "target_text": self.kinds.get(target, {}),
            "distribution": {s: round(p, 4) for s, p in sorted(by_symbol.items(), key=lambda item: -item[1])},
            "selector": self.what.selector,
            **chosen,
            "rolled_back": rolled_back,
        }


def _commits() -> dict[str, str]:
    """The commit of each agent_trajectory submodule the scores depend on."""
    root = Path(__file__).parents[1] / "modules"
    return {
        name: subprocess.run(
            ["git", "-C", str(root / name), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        for name in ("trajectory_parser", "trajectory_embedder", "sfg_constructor", "anomaly_detector")
    }

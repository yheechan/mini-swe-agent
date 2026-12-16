"""Scoring a step's units against the reference, given the units that ran before it, and deciding on the step."""

from collections.abc import Sequence
from dataclasses import dataclass

from minisweagent.intervention.triggers.surprisal.ngram import NGramModel
from minisweagent.intervention.triggers.surprisal.reference import Reference
from minisweagent.intervention.triggers.surprisal.threshold import AGGREGATES, RULES, Scales
from minisweagent.modules.anomaly_detector.src.markov import NOVEL


@dataclass
class When:
    history: int = 1
    """Past units a unit is scored given (1: the study's score, the move from the previous unit)."""
    rule: str = "threshold"
    """`threshold` (scaled surprisal > theta) or `rank` (not among the k most likely)."""
    scale: str = "max"
    """For `threshold`: `max`, `percentile` or `context`."""
    theta: float = 0.5
    k: int = 5
    """For `rank`."""
    aggregate: str = "first"
    """The step's value from its units' values: `first`, `max`, `mean` or `sum`."""


class StepScorer:
    def __init__(
        self,
        reference: Reference,
        when: When,
        histories: Sequence[int],
        *,
        alpha: float = 1.0,
        novel_history: str = "token",
    ):
        """`histories`: every history length to score at (and to record); `novel_history`: `token` keeps NOVEL
        units in the history as one more symbol, as the study does, `skip` leaves them out."""
        self.when, self.novel_history = when, novel_history
        sequences = reference.sequences
        self.model = NGramModel(sequences, reference.sizes, max(histories), alpha)
        self.scales = {n: Scales(self.model, n, sequences) for n in sorted(set(histories))}
        self.rule = RULES[when.rule](
            **({"k": when.k} if when.rule == "rank" else {"scale": when.scale, "theta": when.theta})
        )

    def past(self, history: Sequence[int], n: int) -> tuple:
        """The last n units of the history, as the model takes them."""
        kept = [c for c in history if c != NOVEL] if self.novel_history == "skip" else list(history)
        return tuple(kept[max(0, len(kept) - n) :]) if n else ()

    def score(self, history: Sequence[int], clusters: Sequence[int]) -> list[dict[int, dict]]:
        """Per unit, per history length: surprisal, scaled values, rank. A step's later units are scored given its
        earlier ones."""
        return [
            {n: scales.score(self.past([*history, *clusters[:k]], n), cluster) for n, scales in self.scales.items()}
            for k, cluster in enumerate(clusters)
        ]

    def decide(self, scores: list[dict[int, dict]]) -> tuple[float, bool]:
        """The step's value under the rule, and whether it fires."""
        value = AGGREGATES[self.when.aggregate]([self.rule.value(unit[self.when.history]) for unit in scores])
        return value, self.rule.fires(value)

    @property
    def cutoff(self) -> float:
        return getattr(self.rule, "theta", getattr(self.rule, "k", None))

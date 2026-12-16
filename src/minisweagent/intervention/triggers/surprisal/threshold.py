"""When a unit is surprising: its surprisal S, scaled to 0-1, against a threshold; or its rank.

Scales, for the n-gram model at history n:
- max: S / the largest surprisal the reference can give (over its histories and every cluster)
- percentile: the share of the reference's own moves, in its own runs, less surprising than S
- context: (S - S_min(h)) / (S_max(h) - S_min(h)) over the clusters reachable from the current history h
"""

from bisect import bisect_left
from dataclasses import dataclass

from minisweagent.intervention.triggers.surprisal.ngram import NGramModel


class Scales:
    def __init__(self, model: NGramModel, n: int, sequences: list[list[int]]):
        self.model, self.n = model, n
        self.max = max(model.surprisal(h, c) for h in model.histories(n) for c in model.clusters)
        self.moves = sorted(
            model.surprisal(tuple(sequence[max(0, i - n) : i]), cluster)
            for sequence in sequences
            for i, cluster in enumerate(sequence)
        )

    def score(self, history: tuple, cluster: int) -> dict:
        """The raw surprisal, its three scaled values and the cluster's rank."""
        s = self.model.surprisal(history, cluster)
        span = [self.model.surprisal(history, c) for c in self.model.clusters]
        return {
            "surprisal": s,
            "max": s / self.max,
            "percentile": bisect_left(self.moves, s) / len(self.moves),
            "context": (s - min(span)) / ((max(span) - min(span)) or 1.0),
            "rank": self.model.rank(history, cluster),
        }


@dataclass
class ThresholdRule:
    """Fires when the scaled surprisal is above theta."""

    scale: str = "max"
    theta: float = 0.5

    def value(self, score: dict) -> float:
        return score[self.scale]

    def fires(self, value: float) -> bool:
        return value > self.theta


@dataclass
class RankRule:
    """Fires when the unit's cluster is not among the reference's k most likely next clusters (top-k, as DeepLog)."""

    k: int = 5

    def value(self, score: dict) -> float:
        return score["rank"]

    def fires(self, value: float) -> bool:
        return value > self.k


RULES = {"threshold": ThresholdRule, "rank": RankRule}
#: how the step's value is made from its units' values
AGGREGATES = {"first": lambda values: values[0], "max": max, "mean": lambda v: sum(v) / len(v), "sum": sum}

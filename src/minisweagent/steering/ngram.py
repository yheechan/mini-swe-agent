"""How likely the reference makes the next unit's cluster j, given the past units h:

    P_0(j)     = pi_j
    P_n(j | h) = (c(h, j) + alpha * P_{n-1}(j | h')) / (c(h) + alpha)      h' = h without its oldest unit

`c(h, j)` counts how often the reference runs followed the units h by j; `pi` is the clusters' sizes, with one unit
of mass for NOVEL. A history of one unit is anomaly_detector's `ReferenceModel` (the study's score); a history the
reference never had falls back to the shorter one.
"""

import math
from collections import Counter, defaultdict

from minisweagent.modules.anomaly_detector.src.markov import NOVEL


class NGramModel:
    def __init__(self, sequences: list[list[int]], sizes: dict[int, int], order: int, alpha: float = 1.0):
        self.order, self.alpha = order, alpha
        total = sum(sizes.values()) + 1
        self.background = {cluster: size / total for cluster, size in sizes.items()} | {NOVEL: 1 / total}
        self.counts: dict[tuple, Counter] = defaultdict(Counter)
        for sequence in sequences:
            for i, cluster in enumerate(sequence):
                for n in range(1, min(i, order) + 1):
                    self.counts[tuple(sequence[i - n : i])][cluster] += 1
        self.totals = {history: sum(counts.values()) for history, counts in self.counts.items()}

    @property
    def clusters(self) -> list[int]:
        """Every cluster a unit can land in, NOVEL included."""
        return list(self.background)

    def probability(self, history: tuple, cluster: int) -> float:
        p = self.background.get(cluster, self.background[NOVEL])
        for n in range(1, min(len(history), self.order) + 1):
            past = history[-n:]
            p = (self.counts.get(past, {}).get(cluster, 0) + self.alpha * p) / (self.totals.get(past, 0) + self.alpha)
        return p

    def surprisal(self, history: tuple, cluster: int) -> float:
        return -math.log(max(self.probability(history, cluster), 1e-300))

    def distribution(self, history: tuple) -> dict[int, float]:
        return {cluster: self.probability(history, cluster) for cluster in self.clusters}

    def rank(self, history: tuple, cluster: int) -> int:
        """1 for the reference's most likely next cluster from here."""
        p = self.probability(history, cluster)
        return 1 + sum(q > p for q in self.distribution(history).values())

    def histories(self, n: int) -> list[tuple]:
        """Every history of at most n units the reference had, and the empty one (a run's start)."""
        return [(), *(h for h in self.counts if len(h) <= n)]

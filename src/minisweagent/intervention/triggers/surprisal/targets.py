"""What to steer to: a kind the reference would take next instead of the planned one.

The reference's distribution over clusters is summed per symbol. `submit`, `note` and `other` are never targets
(not in `targets`), nor is the planned symbol, which was just judged surprising.
"""

import random
from collections.abc import Sequence

TARGETS = ("search", "read", "edit", "test", "execute", "check", "env", "vcs", "nav", "patch")


class TargetSelector:
    def __init__(self, targets: Sequence[str] = TARGETS):
        self.targets = set(targets)

    def candidates(self, distribution: dict[str, float], planned: str) -> dict[str, float]:
        """The allowed symbols with their probabilities, most likely first."""
        allowed = {s: p for s, p in distribution.items() if s in self.targets and s != planned}
        return dict(sorted(allowed.items(), key=lambda item: -item[1]))

    def select(self, distribution: dict[str, float], planned: str) -> tuple[str, dict]:
        """The target, and what to record about the choice."""
        raise NotImplementedError


class Argmax(TargetSelector):
    def select(self, distribution: dict[str, float], planned: str) -> tuple[str, dict]:
        return next(iter(self.candidates(distribution, planned))), {}


class Sample(TargetSelector):
    """Drawn from the reference's distribution, sharpened (temperature < 1) or flattened (> 1)."""

    def __init__(self, *, seed: int = 0, temperature: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.random, self.temperature = random.Random(seed), temperature

    def select(self, distribution: dict[str, float], planned: str) -> tuple[str, dict]:
        candidates = self.candidates(distribution, planned)
        weights = [p ** (1 / self.temperature) for p in candidates.values()]
        return self.random.choices(list(candidates), weights)[0], {}


class TopK(TargetSelector):
    """The k most likely kinds are shown (`candidates` in the reason); the most likely one is the target."""

    def __init__(self, *, k: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.k = k

    def select(self, distribution: dict[str, float], planned: str) -> tuple[str, dict]:
        candidates = list(self.candidates(distribution, planned).items())[: self.k]
        return candidates[0][0], {"candidates": candidates}


SELECTORS = {"argmax": Argmax, "sample": Sample, "topk": TopK}

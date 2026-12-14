"""Common bandit interface (Tech Spec §5): select(x), update(x, arm, reward), greedy(x), state(), load()."""
from __future__ import annotations

from typing import Any

import numpy as np

N_CLUSTERS = 8          # library one-hot, features 1..8 of x(q)


def cluster_of(x: np.ndarray) -> int:
    return int(np.argmax(np.asarray(x)[1:1 + N_CLUSTERS]))


def argmax_random(values: np.ndarray, rng: np.random.Generator) -> int:
    """argmax with uniformly random tie-breaking (used during exploration)."""
    best = np.flatnonzero(values == values.max())
    return int(best[0] if len(best) == 1 else rng.choice(best))


def argmax_lowest(values: np.ndarray) -> int:
    """argmax with ties -> lowest arm_id (decision D17, used by greedy())."""
    return int(np.argmax(values))


class Bandit:
    name = "base"

    def __init__(self, n_arms: int = 7, seed: int = 0):
        self.n_arms = n_arms
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def select(self, x: np.ndarray) -> int:
        raise NotImplementedError

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        raise NotImplementedError

    def greedy(self, x: np.ndarray) -> int:
        raise NotImplementedError

    def params(self) -> dict[str, Any]:
        return {}

    def state(self) -> dict[str, Any]:
        raise NotImplementedError

    def load(self, state: dict[str, Any]) -> None:
        raise NotImplementedError

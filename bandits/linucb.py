"""Disjoint LinUCB (Li et al., 2010), §5.1. A_a <- I_d, b_a <- 0; ties -> uniform random."""
from __future__ import annotations

import numpy as np

from bandits.base import Bandit, argmax_lowest, argmax_random


class LinUCB(Bandit):
    name = "linucb"

    def __init__(self, n_arms: int = 7, seed: int = 0, d: int = 14, alpha: float = 1.0):
        super().__init__(n_arms, seed)
        self.d, self.alpha = d, alpha
        self.A = np.stack([np.eye(d) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, d))

    def _theta(self) -> np.ndarray:
        return np.stack([np.linalg.solve(self.A[a], self.b[a]) for a in range(self.n_arms)])

    def scores(self, x: np.ndarray, bonus: bool = True) -> np.ndarray:
        x = np.asarray(x, float)
        theta = self._theta()
        p = theta @ x
        if bonus:
            width = np.array([x @ np.linalg.solve(self.A[a], x) for a in range(self.n_arms)])
            p = p + self.alpha * np.sqrt(np.maximum(width, 0.0))
        return p

    def select(self, x):
        return argmax_random(np.round(self.scores(x), 12), self.rng)

    def update(self, x, arm, reward):
        x = np.asarray(x, float)
        self.A[arm] += np.outer(x, x)
        self.b[arm] += float(reward) * x

    def greedy(self, x):
        return argmax_lowest(np.round(self.scores(x, bonus=False), 12))

    def params(self):
        return {"alpha": self.alpha, "d": self.d}

    def state(self):
        return {"A": self.A.tolist(), "b": self.b.tolist(), "alpha": self.alpha}

    def load(self, state):
        self.A, self.b = np.array(state["A"], float), np.array(state["b"], float)
        self.alpha = state.get("alpha", self.alpha)

"""Linear Thompson sampling with disjoint per-action models (Agrawal and Goyal, 2013), experiment G.

Per action a: precision B_a = lam I + sum x x', f_a = sum r x, posterior mean mu_a = B_a^-1 f_a. A draw is
theta = mu_a + v L z with L L' = B_a^-1 and z standard normal; the action with the highest x' theta is
chosen. B_a^-1 is kept with Sherman-Morrison rank-one updates and recomputed directly every
`refresh` updates and on load, so rounding errors cannot accumulate.

The model treats a 0/1 outcome as linear plus Gaussian noise. Bounded outcomes are sub-Gaussian, so the
regret analysis still applies, but the posterior is not the Bernoulli posterior: predictions can leave
[0, 1] and the noise variance is the same for every task (a Bernoulli outcome's is at most 0.25, so
v near 0.5 is the natural scale).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from bandits.base import Bandit, argmax_lowest, argmax_random


class LinTS(Bandit):
    name = "lints"

    def __init__(self, n_arms: int = 7, seed: int = 0, d: int = 14, lam: float = 1.0, v: float = 0.5,
                 refresh: int = 500):
        super().__init__(n_arms, seed)
        if lam <= 0 or v < 0:
            raise ValueError("lam must be positive and v non-negative")
        self.d, self.lam, self.v, self.refresh = d, float(lam), float(v), int(refresh)
        self.B = np.stack([self.lam * np.eye(d) for _ in range(n_arms)])
        self.Binv = np.stack([np.eye(d) / self.lam for _ in range(n_arms)])
        self.f = np.zeros((n_arms, d))
        self.n_updates = np.zeros(n_arms, dtype=int)

    # ------------------------------------------------------------------ posterior
    def mean(self) -> np.ndarray:
        return np.einsum("aij,aj->ai", self.Binv, self.f)

    def covariance(self, arm: int) -> np.ndarray:
        """Posterior covariance of theta_arm: v^2 B^-1 (symmetrised)."""
        c = self.v ** 2 * self.Binv[arm]
        return 0.5 * (c + c.T)

    def _chol(self, arm: int) -> np.ndarray:
        S = 0.5 * (self.Binv[arm] + self.Binv[arm].T)
        return np.linalg.cholesky(S)

    def sample_theta(self) -> np.ndarray:
        mu = self.mean()
        z = self.rng.standard_normal((self.n_arms, self.d))
        return np.stack([mu[a] + self.v * self._chol(a) @ z[a] for a in range(self.n_arms)])

    # ------------------------------------------------------------------ bandit interface
    def scores(self, x: np.ndarray, sample: bool = True) -> np.ndarray:
        x = np.asarray(x, float)
        theta = self.sample_theta() if sample else self.mean()
        return theta @ x

    def select(self, x):
        return argmax_random(np.round(self.scores(x, sample=True), 12), self.rng)

    def greedy(self, x):
        return argmax_lowest(np.round(self.scores(x, sample=False), 12))

    def update(self, x, arm, reward):
        x = np.asarray(x, float)
        self.B[arm] += np.outer(x, x)
        self.f[arm] += float(reward) * x
        self.n_updates[arm] += 1
        if self.refresh and self.n_updates[arm] % self.refresh == 0:
            self.Binv[arm] = np.linalg.inv(self.B[arm])
        else:                                          # Sherman-Morrison: (B + x x')^-1
            Bx = self.Binv[arm] @ x
            self.Binv[arm] -= np.outer(Bx, Bx) / (1.0 + x @ Bx)

    def fit_batch(self, X: np.ndarray, arms: np.ndarray, rewards: np.ndarray) -> None:
        """Add a batch of (x, arm, reward) observations at once, then recompute every inverse directly."""
        X, arms, rewards = np.asarray(X, float), np.asarray(arms, int), np.asarray(rewards, float)
        for a in range(self.n_arms):
            m = arms == a
            if m.any():
                self.B[a] += X[m].T @ X[m]
                self.f[a] += rewards[m] @ X[m]
                self.n_updates[a] += int(m.sum())
        self.Binv = np.stack([np.linalg.inv(self.B[a]) for a in range(self.n_arms)])

    def params(self):
        return {"lam": self.lam, "v": self.v, "d": self.d, "refresh": self.refresh}

    def state(self) -> dict[str, Any]:
        return {"B": self.B.tolist(), "f": self.f.tolist(), "n_updates": self.n_updates.tolist(),
                "lam": self.lam, "v": self.v, "d": self.d, "refresh": self.refresh,
                "rng": self.rng.bit_generator.state}

    def load(self, state: dict[str, Any]) -> None:
        self.B, self.f = np.array(state["B"], float), np.array(state["f"], float)
        self.n_updates = np.array(state["n_updates"], int)
        self.lam, self.v = float(state["lam"]), float(state["v"])
        self.d, self.refresh = int(state["d"]), int(state["refresh"])
        self.n_arms = len(self.B)
        self.Binv = np.stack([np.linalg.inv(self.B[a]) for a in range(self.n_arms)])
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]

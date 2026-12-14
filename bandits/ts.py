"""Cluster-specific Bernoulli Thompson sampling."""
from __future__ import annotations


import numpy as np

from bandits.base import N_CLUSTERS, Bandit, argmax_lowest, argmax_random, cluster_of


class CTS(Bandit):
    """Independent Bernoulli TS per L1 library cluster (8 clusters)."""
    name = "cts"

    def __init__(self, n_arms: int = 7, seed: int = 0, n_clusters: int = N_CLUSTERS):
        super().__init__(n_arms, seed)
        self.S = np.zeros((n_clusters, n_arms))
        self.F = np.zeros((n_clusters, n_arms))

    def select(self, x):
        c = cluster_of(x)
        return argmax_random(self.rng.beta(self.S[c] + 1, self.F[c] + 1), self.rng)

    def update(self, x, arm, reward):
        c = cluster_of(x)
        r = float(reward)
        if r not in (0.0, 1.0):
            r = float(self.rng.random() < r)
        self.S[c, arm] += r
        self.F[c, arm] += 1 - r

    def greedy(self, x):
        c = cluster_of(x)
        return argmax_lowest((self.S[c] + 1) / (self.S[c] + self.F[c] + 2))

    def posterior_mean(self) -> np.ndarray:
        return (self.S + 1) / (self.S + self.F + 2)

    def state(self):
        return {"S": self.S.tolist(), "F": self.F.tolist()}

    def load(self, state):
        self.S, self.F = np.array(state["S"], float), np.array(state["F"], float)

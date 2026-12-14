"""Bandit algorithms (Tech Spec §5). All share select / update / greedy / state / load."""
from bandits.linucb import LinUCB
from bandits.ts import CTS

ALGORITHMS = {"cts": CTS, "linucb": LinUCB}


def make(name: str, n_arms: int = 7, seed: int = 0, **params):
    cls = ALGORITHMS[name]
    if name == "linucb":
        return cls(n_arms=n_arms, seed=seed, alpha=params.get("alpha", 1.0), d=params.get("d", 14))
    return cls(n_arms=n_arms, seed=seed)

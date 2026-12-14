"""Synthetic Bernoulli tests (Tech Spec §5): each algorithm recovers the best of 7 arms."""
import numpy as np
import pytest

import bandits
from bandits.base import cluster_of


def ctx(cluster: int) -> np.ndarray:
    x = np.zeros(14)
    x[0] = 1
    x[1 + cluster] = 1
    x[9] = 0.5
    return x


def run(b, means_fn, T, rng, clusters=(0,)):
    pulls = np.zeros((max(clusters) + 1, 7))
    for _ in range(T):
        c = clusters[rng.integers(len(clusters))]
        x = ctx(c)
        a = b.select(x)
        r = float(rng.random() < means_fn(c)[a])
        b.update(x, a, r)
        pulls[c, a] += 1
    return pulls


ALL = [("cts", {}), ("linucb", {"alpha": 1.0})]


@pytest.mark.parametrize("name,params", ALL)
@pytest.mark.parametrize("gap", [0.1, 0.2])
def test_finds_best_arm_noncontextual(name, params, gap):
    means = np.array([0.4, 0.4, 0.4 + gap, 0.4, 0.4, 0.4, 0.4])
    wins = 0
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        b = bandits.make(name, seed=seed, **params)
        pulls = run(b, lambda c: means, 10000 if gap < 0.2 else 3000, rng)
        wins += int(b.greedy(ctx(0)) == 2 and pulls[0].argmax() == 2)
    assert wins >= 4, f"{name} found the best arm in only {wins}/5 seeds"


@pytest.mark.parametrize("name,params", [("cts", {}), ("linucb", {"alpha": 1.0})])
def test_contextual_algorithms_learn_per_cluster_best(name, params):
    table = {0: np.array([.2, .2, .7, .2, .2, .2, .2]), 1: np.array([.2, .2, .2, .2, .2, .7, .2])}
    rng = np.random.default_rng(7)
    b = bandits.make(name, seed=1, **params)
    run(b, lambda c: table[c], 4000, rng, clusters=(0, 1))
    assert b.greedy(ctx(0)) == 2 and b.greedy(ctx(1)) == 5


@pytest.mark.parametrize("name,params", ALL)
def test_regret_is_sublinear(name, params):
    means = np.array([0.3, 0.35, 0.5, 0.3, 0.3, 0.3, 0.3])
    rng = np.random.default_rng(11)
    b = bandits.make(name, seed=0, **params)
    regret = []
    for _ in range(4000):
        a = b.select(ctx(0))
        b.update(ctx(0), a, float(rng.random() < means[a]))
        regret.append(means.max() - means[a])
    cum = np.cumsum(regret)
    first, last = cum[999], cum[-1] - cum[-1001]
    assert last < first, f"{name}: regret in last 1000 steps ({last:.1f}) not below first 1000 ({first:.1f})"


def test_greedy_ties_go_to_lowest_arm():
    for name, params in ALL:
        assert bandits.make(name, seed=0, **params).greedy(ctx(0)) == 0


def test_state_roundtrip():
    for name, params in ALL:
        b = bandits.make(name, seed=0, **params)
        for a in range(7):
            b.update(ctx(1), a, a % 2)
        b2 = bandits.make(name, seed=0, **params)
        b2.load(b.state())
        assert b2.greedy(ctx(1)) == b.greedy(ctx(1))


def test_seeded_reproducibility():
    seq = []
    for _ in range(2):
        b = bandits.make("cts", seed=42)
        seq.append([b.select(ctx(3)) for _ in range(20)])
    assert seq[0] == seq[1]
    assert cluster_of(ctx(3)) == 3

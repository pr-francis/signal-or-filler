"""Linear Thompson sampling (experiment G, PROTOCOL.md §9.1): numerical and behavioural checks."""
import json

import numpy as np
import pytest

from adaptcode.routing.learners import make
from bandits.lints import LinTS


def random_updates(b, n, seed=0, d=14):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        x = rng.random(d)
        x[0] = 1.0
        b.update(x, int(rng.integers(b.n_arms)), float(rng.random() < 0.4))


@pytest.mark.parametrize("refresh", [0, 500])
def test_sherman_morrison_matches_direct_inverse(refresh):
    b = LinTS(seed=0, lam=0.1, refresh=refresh)
    random_updates(b, 3000)
    for a in range(b.n_arms):
        direct = np.linalg.inv(b.B[a])
        assert np.allclose(b.Binv[a], direct, rtol=1e-8, atol=1e-10)
        assert np.allclose(b.mean()[a], np.linalg.solve(b.B[a], b.f[a]), atol=1e-9)


def test_covariance_symmetric_positive_definite():
    b = LinTS(seed=1, lam=1.0, v=0.5)
    random_updates(b, 1500, seed=1)
    for a in range(b.n_arms):
        c = b.covariance(a)
        assert np.allclose(c, c.T)
        assert np.linalg.eigvalsh(c).min() > 0


def test_sampling_scale_matches_posterior():
    b = LinTS(n_arms=2, seed=2, d=3, lam=1.0, v=0.5)
    rng = np.random.default_rng(3)
    for _ in range(200):
        x = np.r_[1.0, rng.random(2)]
        b.update(x, 0, float(rng.random() < 0.5))
    draws = np.stack([b.sample_theta()[0] for _ in range(40_000)])
    emp = np.cov(draws.T)
    target = b.covariance(0)
    assert np.allclose(draws.mean(0), b.mean()[0], atol=4 * np.sqrt(np.diag(target).max() / 40_000) + 1e-6)
    assert np.allclose(emp, target, rtol=0.05, atol=0.05 * np.abs(target).max())


def test_state_round_trip_reproduces_later_draws():
    b = LinTS(seed=4, lam=1.0, v=0.5)
    random_updates(b, 700, seed=4)
    saved = json.loads(json.dumps(b.state()))
    x = np.r_[1.0, np.linspace(0, 1, 13)]
    after = [b.select(x) for _ in range(50)]
    c = LinTS(seed=999)
    c.load(saved)
    assert [c.select(x) for _ in range(50)] == after
    assert np.allclose(c.Binv, b.Binv)


def test_fit_batch_equals_sequential_updates():
    rng = np.random.default_rng(5)
    X = rng.random((300, 14))
    X[:, 0] = 1
    arms, r = rng.integers(0, 7, 300), (rng.random(300) < 0.4).astype(float)
    a, b = LinTS(lam=0.1), LinTS(lam=0.1)
    a.fit_batch(X, arms, r)
    for x, arm, rr in zip(X, arms, r):
        b.update(x, int(arm), rr)
    assert np.allclose(a.mean(), b.mean(), atol=1e-9)
    assert np.allclose(a.Binv, b.Binv, atol=1e-9)


def ctx(cluster):
    x = np.zeros(14)
    x[0], x[1 + cluster], x[9] = 1, 1, 0.5
    return x


def test_known_signal_learns_per_cluster_best():
    table = {0: np.array([.2, .2, .7, .2, .2, .2, .2]), 1: np.array([.2, .2, .2, .2, .2, .7, .2])}
    rng = np.random.default_rng(7)
    b = make("lints", seed=1, lam=1.0, v=0.5)
    for _ in range(4000):
        c = int(rng.integers(2))
        a = b.select(ctx(c))
        b.update(ctx(c), a, float(rng.random() < table[c][a]))
    assert b.greedy(ctx(0)) == 2 and b.greedy(ctx(1)) == 5


def test_no_signal_reward_matches_chance():
    rng = np.random.default_rng(8)
    rewards = []
    for seed in range(3):
        b = make("lints", seed=seed, lam=1.0, v=0.5)
        for _ in range(2000):
            a = b.select(ctx(0))
            r = float(rng.random() < 0.44)
            b.update(ctx(0), a, r)
            rewards.append(r)
    assert abs(np.mean(rewards) - 0.44) < 0.03


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        LinTS(lam=0)
    with pytest.raises(ValueError):
        LinTS(v=-1)

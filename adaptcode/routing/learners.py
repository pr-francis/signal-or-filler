"""Batch and sequential learners for whole-document routing.

An observation set is three arrays over (task, action) labels: `rows` (task index), `arms`, `rewards`.
Full information gives every training task's seven labels; a matched log gives one per training task.
Every batch learner returns a scorer: a function from feature rows to an (n, 7) array of scores. The
held-out decision is the highest score after rounding to 12 decimals, ties to the lowest action, so a
tie with no retrieval chooses no retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

import bandits
from adaptcode.routing.logistic import Logistic, log_loss
from bandits.lints import LinTS

N_ARMS = 7
C_GRID = (0.1, 1.0, 10.0)
LAM_GRID = (0.1, 1.0, 10.0)
V_GRID = (0.25, 0.5, 1.0)

Scorer = Callable[[np.ndarray], np.ndarray]


def make(name: str, n_arms: int = N_ARMS, seed: int = 0, **params):
    """bandits.make for the existing learners; LinTS is built here so the frozen registry stays unchanged."""
    if name == "lints":
        return LinTS(n_arms=n_arms, seed=seed, d=params.get("d", 14), lam=params.get("lam", 1.0),
                     v=params.get("v", 0.5), refresh=params.get("refresh", 500))
    return bandits.make(name, n_arms=n_arms, seed=seed, **params)


@dataclass
class Obs:
    rows: np.ndarray
    arms: np.ndarray
    rewards: np.ndarray

    def subset(self, task_mask: np.ndarray) -> "Obs":
        keep = task_mask[self.rows]
        return Obs(self.rows[keep], self.arms[keep], self.rewards[keep])

    @property
    def n(self) -> int:
        return int(len(self.rows))


def full_information(R: np.ndarray, tasks: np.ndarray) -> Obs:
    rows = np.repeat(tasks, R.shape[1])
    arms = np.tile(np.arange(R.shape[1]), len(tasks))
    return Obs(rows, arms, R[rows, arms].astype(float))


def uniform_log(R: np.ndarray, tasks: np.ndarray, rng: np.random.Generator) -> Obs:
    """One action per training task, drawn uniformly (probability 1/7), outcome independent."""
    arms = rng.integers(0, R.shape[1], len(tasks))
    return Obs(np.asarray(tasks), arms, R[tasks, arms].astype(float))


def decide(scores: np.ndarray) -> np.ndarray:
    return np.argmax(np.round(scores, 12), axis=1)


def cluster_of(X: np.ndarray) -> np.ndarray:
    return np.argmax(X[:, 1:9], axis=1)


# static rules
def arm_means(obs: Obs, n_arms: int = N_ARMS) -> np.ndarray:
    s = np.bincount(obs.arms, obs.rewards, minlength=n_arms)
    n = np.bincount(obs.arms, minlength=n_arms)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), -np.inf)


def fit_best_fixed(X: np.ndarray, obs: Obs) -> tuple[Scorer, dict]:
    a = int(np.argmax(np.round(arm_means(obs), 12)))
    def scorer(Xq):
        s = np.zeros((len(Xq), N_ARMS))
        s[:, a] = 1.0
        return s
    return scorer, {"arm": a}


def fit_per_library(X: np.ndarray, obs: Obs) -> tuple[Scorer, dict]:
    best = int(np.argmax(np.round(arm_means(obs), 12)))
    cl = cluster_of(X)[obs.rows]
    table = {}
    for c in np.unique(cl):
        m = cl == c
        table[int(c)] = int(np.argmax(np.round(arm_means(Obs(obs.rows[m], obs.arms[m], obs.rewards[m])), 12)))
    def scorer(Xq):
        s = np.zeros((len(Xq), N_ARMS))
        for i, c in enumerate(cluster_of(Xq)):
            s[i, table.get(int(c), best)] = 1.0
        return s
    return scorer, {"arms": table, "fallback": best}


def fit_cts(X: np.ndarray, obs: Obs, seed: int = 0) -> tuple[Scorer, dict]:
    """The existing CTS class, given the observations once each; greedy() = Beta posterior means."""
    b = bandits.make("cts", seed=seed)
    for i, a, r in zip(obs.rows, obs.arms, obs.rewards):
        b.update(X[i], int(a), float(r))
    def scorer(Xq):
        pm = b.posterior_mean()
        return pm[cluster_of(Xq)]
    return scorer, {"pseudo_counts": float((b.S + b.F).sum()), "labels": obs.n}


# linear models
def fit_linucb(X: np.ndarray, obs: Obs, alpha: float = 1.0) -> tuple[Scorer, dict]:
    """The existing LinUCB class with every observation added once; greedy() is its ridge prediction."""
    b = bandits.make("linucb", seed=0, alpha=alpha, d=X.shape[1])
    for i, a, r in zip(obs.rows, obs.arms, obs.rewards):
        b.update(X[i], int(a), float(r))
    theta = b._theta()
    return (lambda Xq: np.asarray(Xq, float) @ theta.T), {"alpha": alpha}


def fit_lints_mean(X: np.ndarray, obs: Obs, lam: float) -> tuple[Scorer, dict, LinTS]:
    b = make("lints", seed=0, lam=lam, v=0.5, d=X.shape[1])
    b.fit_batch(X[obs.rows], obs.arms, obs.rewards)
    mu = b.mean()
    return (lambda Xq: np.asarray(Xq, float) @ mu.T), {"lam": lam}, b


def squared_error(scorer: Scorer, X: np.ndarray, obs: Obs) -> float:
    if obs.n == 0:
        return 0.0
    pred = scorer(X[obs.rows])[np.arange(obs.n), obs.arms]
    return float(((pred - obs.rewards) ** 2).sum())


# supervised
class Standardiser:
    """Features 1..13 standardised with fitting-task statistics; feature 0 (the constant) is dropped
    because the logistic model has its own unpenalised intercept. Zero-spread columns stay unscaled."""

    def __init__(self, X: np.ndarray):
        Z = np.asarray(X, float)[:, 1:]
        self.mu = Z.mean(0)
        sd = Z.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        self.mu = np.where(sd > 0, self.mu, 0.0)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, float)[:, 1:] - self.mu) / self.sd


@dataclass
class SupervisedFit:
    C: float
    models: list = field(default_factory=list)          # Logistic or ("const", p)
    scaler: Standardiser | None = None
    fallbacks: list = field(default_factory=list)

    def proba(self, Xq: np.ndarray) -> np.ndarray:
        Z = self.scaler(Xq)
        out = np.empty((len(Xq), len(self.models)))
        for a, m in enumerate(self.models):
            out[:, a] = m[1] if isinstance(m, tuple) else m.predict_proba(Z)
        return out


def fit_supervised_C(X: np.ndarray, obs: Obs, C: float) -> SupervisedFit:
    tasks = np.unique(obs.rows)
    sc = Standardiser(X[tasks])
    pooled = float(obs.rewards.mean()) if obs.n else 0.5
    fit = SupervisedFit(C=C, scaler=sc)
    for a in range(N_ARMS):
        m = obs.arms == a
        y = obs.rewards[m]
        if m.sum() == 0:
            fit.models.append(("const", pooled))
            fit.fallbacks.append((a, "no rows"))
        elif y.min() == y.max():
            fit.models.append(("const", (y.sum() + 1) / (len(y) + 2)))
            fit.fallbacks.append((a, "constant labels"))
        else:
            lr = Logistic(C=C).fit(sc(X[obs.rows[m]]), y)
            if not lr.converged:
                raise RuntimeError(f"logistic fit for action {a} did not converge (grad {lr.grad_norm:.2e})")
            fit.models.append(lr)
    return fit


def tune(X: np.ndarray, obs: Obs, inner: np.ndarray, grid, fit_fn, loss_fn, prefer) -> tuple[float, dict]:
    """Choose a grid value by the summed inner-fold loss over the observations of held-out inner tasks.
    `inner` gives each task's inner fold (-1 outside this outer training set); `prefer` breaks ties."""
    losses = {}
    for g in grid:
        tot = 0.0
        for j in sorted(set(inner[inner >= 0].tolist())):
            tr, va = obs.subset((inner >= 0) & (inner != j)), obs.subset(inner == j)
            tot += loss_fn(fit_fn(X, tr, g), X, va)
        losses[g] = round(tot, 9)
    best = min(losses.values())
    choice = prefer([g for g in grid if losses[g] == best])
    return choice, losses


def supervised_loss(fit: SupervisedFit, X: np.ndarray, obs: Obs) -> float:
    if obs.n == 0:
        return 0.0
    p = fit.proba(X[obs.rows])[np.arange(obs.n), obs.arms]
    return log_loss(obs.rewards, p)


def fit_supervised(X: np.ndarray, obs: Obs, inner: np.ndarray) -> tuple[Scorer, dict, SupervisedFit]:
    C, losses = tune(X, obs, inner, C_GRID, fit_supervised_C, supervised_loss, prefer=min)
    fit = fit_supervised_C(X, obs, C)
    return fit.proba, {"C": C, "inner_logloss": losses, "fallbacks": fit.fallbacks}, fit


def fit_lints_tuned(X: np.ndarray, obs: Obs, inner: np.ndarray) -> tuple[Scorer, dict, LinTS]:
    lam, losses = tune(X, obs, inner, LAM_GRID, lambda X_, o, g: fit_lints_mean(X_, o, g)[0],
                       squared_error, prefer=max)
    scorer, info, b = fit_lints_mean(X, obs, lam)
    return scorer, {"lam": lam, "inner_sq_error": losses}, b


# sequential
def one_pass(name: str, params: dict, X: np.ndarray, R: np.ndarray, order: np.ndarray, seed: int):
    """The learner chooses its own action on each task once and sees only that stored outcome."""
    params = dict(params)
    if name in ("linucb", "lints"):
        params.setdefault("d", X.shape[1])
    b = make(name, n_arms=R.shape[1], seed=seed, **params)
    arms = np.empty(len(order), int)
    for t, i in enumerate(order):
        a = b.select(X[i])
        b.update(X[i], a, R[i, a])
        arms[t] = a
    return b, arms


def greedy_scores(b, Xq: np.ndarray) -> np.ndarray:
    """Scores whose argmax is the learner's greedy() choice (ties to the lowest action)."""
    if b.name == "cts":
        return b.posterior_mean()[cluster_of(Xq)]
    if b.name == "linucb":
        return np.asarray(Xq, float) @ b._theta().T
    if b.name == "lints":
        return np.asarray(Xq, float) @ b.mean().T
    raise ValueError(b.name)

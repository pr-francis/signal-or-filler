"""L2-regularised logistic regression with an unpenalised intercept.

Objective, as scikit-learn's LogisticRegression(C=C): C * sum(log-loss) + 0.5 * ||w||^2, minimised with
L-BFGS. scikit-learn is not a project dependency, so this small solver is used and tested instead.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit


def objective(params: np.ndarray, X: np.ndarray, y: np.ndarray, C: float) -> tuple[float, np.ndarray]:
    w, b = params[:-1], params[-1]
    z = X @ w + b
    # log-loss = -[y log s(z) + (1 - y) log s(-z)]
    loss = -(y * log_expit(z) + (1 - y) * log_expit(-z)).sum()
    g = expit(z) - y
    grad = np.concatenate([C * (X.T @ g) + w, [C * g.sum()]])
    return C * loss + 0.5 * w @ w, grad


class Logistic:
    def __init__(self, C: float = 1.0, tol: float = 1e-10, max_iter: int = 2000):
        self.C, self.tol, self.max_iter = float(C), tol, max_iter
        self.coef_: np.ndarray | None = None
        self.intercept_ = 0.0
        self.converged = False
        self.grad_norm = np.nan

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Logistic":
        X, y = np.asarray(X, float), np.asarray(y, float)
        x0 = np.zeros(X.shape[1] + 1)
        p = min(max(y.mean(), 1e-6), 1 - 1e-6)
        x0[-1] = np.log(p / (1 - p))
        res = minimize(objective, x0, args=(X, y, self.C), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter, "gtol": self.tol, "ftol": 1e-15})
        self.coef_, self.intercept_ = res.x[:-1], float(res.x[-1])
        self.grad_norm = float(np.abs(objective(res.x, X, y, self.C)[1]).max())
        # converged when the gradient of the objective, per unit of C * n (the scale of the loss term),
        # is negligible; L-BFGS can stop on a line-search limit at that point and report no success
        self.converged = bool(res.success) or self.grad_norm / (self.C * max(len(y), 1)) < 1e-7
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return expit(self.decision_function(X))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum())

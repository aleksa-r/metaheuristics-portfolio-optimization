"""Mean-risk portfolio selection solved with metaheuristics.

The textbook problem: choose long-only weights ``w`` (summing to 1, optionally boxed
between ``min_weight`` and ``max_weight``) that minimise a *risk measure* subject to a
minimum expected return. Sweeping the required return traces the *efficient frontier*.

Four risk measures are available, all computed from historical return scenarios:

=============  ====================================================================
``variance``   standard deviation of portfolio returns (Markowitz, 1952)
``semivar``    downside deviation - only returns below the mean count (Markowitz, 1959)
``mad``        mean absolute deviation from the mean (Konno & Yamazaki, 1991)
``cvar``       expected loss in the worst ``1 - alpha`` share of scenarios
               (Rockafellar & Uryasev, 2000)
=============  ====================================================================

Metaheuristics are not the fastest way to solve the convex cases (variance, MAD, CVaR
have exact solvers), but they handle any risk measure or constraint you can write as
a function, which is what makes them interesting. :func:`exact_min_variance` gives an
exact reference so you can see how close the heuristics get.

This module is for learning and experimentation, not investment advice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .algorithms import minimize

RISK_MEASURES = ("variance", "semivar", "mad", "cvar")
TRADING_DAYS = 252


# ------------------------------------------------------------------ risk measures (batch)


def portfolio_risk(R: np.ndarray, W: np.ndarray, measure: str = "variance", alpha: float = 0.95):
    """Risk of each portfolio in ``W`` (``(k, n)``) over scenarios ``R`` (``(T, n)``)."""
    W = np.atleast_2d(W)
    P = R @ W.T  # (T, k) portfolio returns per scenario
    mu = P.mean(axis=0)
    if measure == "variance":
        return P.std(axis=0, ddof=1)
    if measure == "semivar":
        down = np.minimum(P - mu, 0.0)
        return np.sqrt((down**2).mean(axis=0))
    if measure == "mad":
        return np.abs(P - mu).mean(axis=0)
    if measure == "cvar":
        k = max(1, int(np.ceil((1 - alpha) * len(P))))
        worst = np.sort(P, axis=0)[:k]  # the k worst returns per portfolio
        return -worst.mean(axis=0)  # expected loss (positive = bad)
    raise ValueError(f"unknown risk measure {measure!r}; choose from {RISK_MEASURES}")


# ------------------------------------------------------------- feasible weights (repair)


def project_to_simplex(V: np.ndarray, lo: float = 0.0, hi: float = 1.0, iters: int = 60) -> np.ndarray:
    """Project rows of ``V`` onto ``{w : sum(w) = 1, lo <= w_i <= hi}``.

    Uses bisection on the shift ``tau`` in ``w = clip(v - tau, lo, hi)``; the sum is
    monotone in ``tau`` so the projection is exact up to floating point.
    """
    V = np.atleast_2d(np.asarray(V, dtype=float))
    n = V.shape[1]
    if n * lo > 1 + 1e-12 or n * hi < 1 - 1e-12:
        raise ValueError(f"infeasible bounds: {n} assets with weights in [{lo}, {hi}] cannot sum to 1")
    a = (V.min(axis=1) - hi)[:, None]  # sum >= 1 here
    b = (V.max(axis=1) - lo)[:, None]  # sum <= 1 here
    for _ in range(iters):
        tau = (a + b) / 2
        s = np.clip(V - tau, lo, hi).sum(axis=1, keepdims=True)
        a = np.where(s > 1, tau, a)
        b = np.where(s > 1, b, tau)
    return np.clip(V - (a + b) / 2, lo, hi)


# ---------------------------------------------------------------------------- problem


@dataclass
class PortfolioProblem:
    """Minimise risk subject to ``mean return >= target`` with box-bounded weights.

    Args:
        returns: ``(T, n)`` array or DataFrame of periodic (e.g. daily) returns.
        risk: One of :data:`RISK_MEASURES`.
        alpha: Confidence level for CVaR.
        min_weight: Lower bound for each weight.
        max_weight: Upper bound for each weight.
        target_return: Required mean periodic return (``None`` = minimum risk).
        penalty: Weight of the return shortfall in the objective.
    """

    returns: np.ndarray | pd.DataFrame
    risk: str = "variance"
    alpha: float = 0.95
    min_weight: float = 0.0
    max_weight: float = 1.0
    target_return: float | None = None
    penalty: float = 1e3

    def __post_init__(self) -> None:
        if isinstance(self.returns, pd.DataFrame):
            self.assets = list(self.returns.columns)
            self.R = self.returns.to_numpy(dtype=float)
        else:
            self.R = np.asarray(self.returns, dtype=float)
            self.assets = [f"asset_{i}" for i in range(self.R.shape[1])]
        if self.R.ndim != 2 or np.isnan(self.R).any():
            raise ValueError("returns must be a 2-D table without missing values")
        if self.risk not in RISK_MEASURES:
            raise ValueError(f"unknown risk measure {self.risk!r}; choose from {RISK_MEASURES}")
        self.mu = self.R.mean(axis=0)
        project_to_simplex(np.ones((1, self.n)), self.min_weight, self.max_weight)  # validates bounds

    @property
    def n(self) -> int:
        return self.R.shape[1]

    def weights(self, X: np.ndarray) -> np.ndarray:
        """Map raw search positions in ``[0, 1]^n`` to feasible weights."""
        return project_to_simplex(X, self.min_weight, self.max_weight)

    def objective(self, X: np.ndarray) -> np.ndarray:
        """Batch objective: risk + penalty * return shortfall."""
        W = self.weights(X)
        cost = portfolio_risk(self.R, W, self.risk, self.alpha)
        if self.target_return is not None:
            cost = cost + self.penalty * np.maximum(0.0, self.target_return - W @ self.mu)
        return cost

    def max_return(self) -> float:
        """Highest achievable mean return under the weight bounds (greedy fill)."""
        w = np.full(self.n, self.min_weight)
        left = 1 - w.sum()
        for i in np.argsort(-self.mu):
            add = min(self.max_weight - w[i], left)
            w[i] += add
            left -= add
        return float(w @ self.mu)

    def solve(self, method: str = "abc", population: int = 40, max_iter: int = 200, seed=None, **kw):
        """Optimise and return a :class:`PortfolioResult`."""
        res = minimize(self.objective, [(0.0, 1.0)] * self.n, method=method, population=population,
                       max_iter=max_iter, seed=seed, vectorized=True, **kw)
        w = self.weights(res.x)[0]
        return PortfolioResult.from_weights(self, w, history=res.history, algorithm=res.algorithm)


@dataclass
class PortfolioResult:
    weights: pd.Series
    mean_return: float
    risk: float
    risk_measure: str
    volatility: float
    algorithm: str = ""
    history: np.ndarray | None = None

    @classmethod
    def from_weights(cls, problem: PortfolioProblem, w: np.ndarray, **kw) -> PortfolioResult:
        w = np.asarray(w, dtype=float)
        return cls(
            weights=pd.Series(w, index=problem.assets, name="weight"),
            mean_return=float(w @ problem.mu),
            risk=float(portfolio_risk(problem.R, w, problem.risk, problem.alpha)[0]),
            risk_measure=problem.risk,
            volatility=float(portfolio_risk(problem.R, w, "variance")[0]),
            **kw,
        )

    def annualized(self, periods: int = TRADING_DAYS) -> dict[str, float]:
        """Annualised return and volatility (simple scaling, for display)."""
        return {
            "return": self.mean_return * periods,
            "volatility": self.volatility * np.sqrt(periods),
        }


def efficient_frontier(
    returns,
    risk: str = "variance",
    n_points: int = 12,
    method: str = "abc",
    alpha: float = 0.95,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    population: int = 40,
    max_iter: int = 200,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Trace the efficient frontier by sweeping the required return.

    Returns one row per frontier point with ``target``, ``mean_return``, ``risk``,
    ``volatility``, ``efficient`` (non-dominated) and one column per asset weight.
    """
    base = PortfolioProblem(returns, risk, alpha, min_weight, max_weight)
    lo = base.solve(method, population, max_iter, seed).mean_return  # minimum-risk portfolio
    hi = base.max_return()
    rows = []
    for k, target in enumerate(np.linspace(lo, hi, n_points)):
        prob = PortfolioProblem(returns, risk, alpha, min_weight, max_weight, target_return=target)
        r = prob.solve(method, population, max_iter, None if seed is None else seed + k + 1)
        rows.append({"target": target, "mean_return": r.mean_return, "risk": r.risk,
                     "volatility": r.volatility, **r.weights.to_dict()})
    df = pd.DataFrame(rows)
    df.insert(4, "efficient", ~is_dominated(df["risk"].to_numpy(), df["mean_return"].to_numpy()))
    return df


def is_dominated(risk: np.ndarray, ret: np.ndarray) -> np.ndarray:
    """``True`` where another point has lower-or-equal risk and higher-or-equal return
    (strictly better in at least one)."""
    risk, ret = np.asarray(risk), np.asarray(ret)
    better_or_eq = (risk[None, :] <= risk[:, None]) & (ret[None, :] >= ret[:, None])
    strictly = (risk[None, :] < risk[:, None]) | (ret[None, :] > ret[:, None])
    return (better_or_eq & strictly).any(axis=1)


def exact_min_variance(returns, min_weight: float = 0.0, max_weight: float = 1.0) -> pd.Series:
    """Exact long-only minimum-variance weights (SLSQP), as a reference solution."""
    from scipy.optimize import minimize as sp_minimize

    prob = PortfolioProblem(returns, "variance", min_weight=min_weight, max_weight=max_weight)
    cov = np.cov(prob.R, rowvar=False)
    n = prob.n
    res = sp_minimize(
        lambda w: w @ cov @ w, np.full(n, 1 / n), jac=lambda w: 2 * cov @ w, method="SLSQP",
        bounds=[(min_weight, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    return pd.Series(res.x, index=prob.assets, name="weight")

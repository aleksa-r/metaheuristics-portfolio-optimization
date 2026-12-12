"""Shared pieces for all optimisers: bounds handling, evaluation and the result object."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

#: An objective maps a batch of candidates ``(n, d)`` to costs ``(n,)``.
#: Plain functions of one vector ``(d,)`` are accepted too (see :func:`as_batch`).
Objective = Callable[[np.ndarray], np.ndarray]


@dataclass
class OptimizeResult:
    """Outcome of an optimisation run.

    Attributes:
        x: Best solution found.
        fun: Objective value at ``x``.
        nfev: Number of objective evaluations.
        nit: Number of iterations.
        history: Best cost after each iteration (for convergence plots).
        algorithm: Name of the algorithm.
        populations: Population positions per iteration, if recording was requested.
    """

    x: np.ndarray
    fun: float
    nfev: int
    nit: int
    history: np.ndarray
    algorithm: str
    populations: list[np.ndarray] = field(default_factory=list, repr=False)

    def __str__(self) -> str:
        return f"{self.algorithm}: f(x*)={self.fun:.6g} after {self.nit} iterations / {self.nfev} evaluations"


def check_bounds(bounds) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``[(low, high), ...]`` (one pair per dimension) into two float arrays."""
    b = np.asarray(bounds, dtype=float)
    if b.ndim != 2 or b.shape[1] != 2:
        raise ValueError("bounds must be a sequence of (low, high) pairs, one per dimension")
    lo, hi = b[:, 0], b[:, 1]
    if np.any(hi <= lo):
        raise ValueError("every upper bound must be greater than its lower bound")
    return lo, hi


def as_batch(func: Callable, vectorized: bool) -> Objective:
    """Wrap a single-vector objective so it can be called with a whole population."""
    if vectorized:
        return lambda X: np.asarray(func(X), dtype=float).reshape(-1)
    return lambda X: np.array([float(func(x)) for x in X])


class Evaluator:
    """Counts objective evaluations and keeps the best solution seen so far."""

    def __init__(self, func: Callable, vectorized: bool):
        self._f = as_batch(func, vectorized)
        self.nfev = 0
        self.best_x: np.ndarray | None = None
        self.best_f = np.inf

    def __call__(self, X: np.ndarray) -> np.ndarray:
        f = self._f(X)
        if f.shape != (len(X),):
            raise ValueError("objective must return one value per candidate")
        f = np.where(np.isfinite(f), f, np.inf)
        self.nfev += len(X)
        i = int(np.argmin(f))
        if f[i] < self.best_f:
            self.best_f, self.best_x = float(f[i]), X[i].copy()
        return f

"""Classic test functions for comparing optimisers. All are vectorised: ``f(X)`` with
``X`` of shape ``(n, d)`` returns ``(n,)`` and every global minimum value is 0."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def sphere(X: np.ndarray) -> np.ndarray:
    """Convex bowl - the easiest case."""
    return np.sum(np.atleast_2d(X) ** 2, axis=1)


def rastrigin(X: np.ndarray) -> np.ndarray:
    """Highly multimodal: a regular grid of local minima around the global one."""
    X = np.atleast_2d(X)
    return 10 * X.shape[1] + np.sum(X**2 - 10 * np.cos(2 * np.pi * X), axis=1)


def rosenbrock(X: np.ndarray) -> np.ndarray:
    """Narrow curved valley: easy to find, hard to follow to the minimum at (1, ..., 1)."""
    X = np.atleast_2d(X)
    return np.sum(100 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1 - X[:, :-1]) ** 2, axis=1)


def ackley(X: np.ndarray) -> np.ndarray:
    """Nearly flat outer region with a deep hole in the middle."""
    X = np.atleast_2d(X)
    d = X.shape[1]
    a = -20 * np.exp(-0.2 * np.sqrt(np.sum(X**2, axis=1) / d))
    b = -np.exp(np.sum(np.cos(2 * np.pi * X), axis=1) / d)
    return a + b + 20 + np.e


def griewank(X: np.ndarray) -> np.ndarray:
    """Many shallow local minima superimposed on a bowl."""
    X = np.atleast_2d(X)
    i = np.sqrt(np.arange(1, X.shape[1] + 1))
    return 1 + np.sum(X**2, axis=1) / 4000 - np.prod(np.cos(X / i), axis=1)


@dataclass(frozen=True)
class Benchmark:
    name: str
    func: Callable[[np.ndarray], np.ndarray]
    low: float
    high: float
    optimum: float  # coordinate of the global minimum in every dimension
    description: str

    def bounds(self, dim: int) -> list[tuple[float, float]]:
        return [(self.low, self.high)] * dim


BENCHMARKS: dict[str, Benchmark] = {
    b.name: b
    for b in [
        Benchmark("sphere", sphere, -5.12, 5.12, 0.0, sphere.__doc__),
        Benchmark("rastrigin", rastrigin, -5.12, 5.12, 0.0, rastrigin.__doc__),
        Benchmark("rosenbrock", rosenbrock, -2.048, 2.048, 1.0, rosenbrock.__doc__),
        Benchmark("ackley", ackley, -32.768, 32.768, 0.0, ackley.__doc__),
        Benchmark("griewank", griewank, -600.0, 600.0, 0.0, griewank.__doc__),
    ]
}

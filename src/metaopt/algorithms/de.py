"""Differential Evolution, DE/rand/1/bin (Storn & Price, 1997).

For each member a *mutant* is built from three other random members
(``a + F * (b - c)``), mixed with the member by binomial crossover, and the trial
replaces the member if it is at least as good.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..base import Evaluator, OptimizeResult, check_bounds


def differential_evolution(
    func: Callable,
    bounds,
    pop_size: int = 40,
    max_iter: int = 200,
    F: float = 0.7,
    CR: float = 0.9,
    seed: int | None = None,
    vectorized: bool = False,
    record_population: bool = False,
    callback: Callable[[int, float], None] | None = None,
) -> OptimizeResult:
    """Minimise ``func`` within box ``bounds`` with Differential Evolution.

    Args:
        func: Objective. Takes one vector, or a ``(n, d)`` batch if ``vectorized``.
        bounds: Sequence of ``(low, high)`` per dimension.
        pop_size: Population size (at least 4).
        max_iter: Number of generations.
        F: Differential weight (mutation scale), typically 0.5-0.9.
        CR: Crossover probability.
        seed: Random seed.
        vectorized: Whether ``func`` accepts a batch of candidates.
        record_population: Keep every generation's positions.
        callback: Called as ``callback(iteration, best_cost)``.
    """
    if pop_size < 4:
        raise ValueError("pop_size must be at least 4")
    rng = np.random.default_rng(seed)
    lo, hi = check_bounds(bounds)
    dim = len(lo)
    evaluate = Evaluator(func, vectorized)

    pop = rng.uniform(lo, hi, (pop_size, dim))
    cost = evaluate(pop)
    history = np.empty(max_iter)
    pops: list[np.ndarray] = []
    idx = np.arange(pop_size)

    for it in range(max_iter):
        # three distinct partners per member, all different from the member itself
        r = np.array([rng.choice(np.delete(idx, i), 3, replace=False) for i in idx])
        mutant = pop[r[:, 0]] + F * (pop[r[:, 1]] - pop[r[:, 2]])
        cross = rng.random((pop_size, dim)) < CR
        cross[idx, rng.integers(0, dim, pop_size)] = True  # at least one gene from the mutant
        trial = np.clip(np.where(cross, mutant, pop), lo, hi)

        trial_cost = evaluate(trial)
        better = trial_cost <= cost
        pop[better], cost[better] = trial[better], trial_cost[better]

        history[it] = evaluate.best_f
        if record_population:
            pops.append(pop.copy())
        if callback:
            callback(it, evaluate.best_f)

    return OptimizeResult(
        x=evaluate.best_x, fun=evaluate.best_f, nfev=evaluate.nfev, nit=max_iter,
        history=history, algorithm="DE", populations=pops,
    )

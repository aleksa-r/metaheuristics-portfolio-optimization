"""Artificial Bee Colony (Karaboga, 2005).

A colony of bees exploits *food sources* (candidate solutions):

* **employed bees** - each source is perturbed towards/away from a random other source
  in one random dimension and replaced if the new position is better;
* **onlooker bees** - sources are revisited with probability proportional to their
  fitness, concentrating effort on good regions;
* **scout bees** - a source that has not improved for ``limit`` trials is abandoned
  and replaced by a random new one, which keeps the search from stagnating.

Reference: D. Karaboga, *An idea based on honey bee swarm for numerical optimization*,
Technical Report TR06, Erciyes University, 2005.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..base import Evaluator, OptimizeResult, check_bounds


def _fitness(cost: np.ndarray) -> np.ndarray:
    """Karaboga's fitness transform; valid for negative costs as well."""
    return np.where(cost >= 0, 1.0 / (1.0 + cost), 1.0 + np.abs(cost))


def artificial_bee_colony(
    func: Callable,
    bounds,
    n_bees: int = 40,
    max_iter: int = 200,
    limit: int | None = None,
    seed: int | None = None,
    vectorized: bool = False,
    record_population: bool = False,
    callback: Callable[[int, float], None] | None = None,
) -> OptimizeResult:
    """Minimise ``func`` within box ``bounds`` with Artificial Bee Colony.

    Args:
        func: Objective. Takes one vector, or a ``(n, d)`` batch if ``vectorized``.
        bounds: Sequence of ``(low, high)`` per dimension.
        n_bees: Number of food sources (= employed bees = onlooker bees).
        max_iter: Number of iterations (cycles).
        limit: Trials without improvement before a source is abandoned.
            Defaults to ``n_bees * dim / 2`` as suggested by Karaboga.
        seed: Random seed for reproducible runs.
        vectorized: Whether ``func`` accepts a batch of candidates.
        record_population: Keep every iteration's positions (useful for animations).
        callback: Called as ``callback(iteration, best_cost)`` after each iteration.
    """
    rng = np.random.default_rng(seed)
    lo, hi = check_bounds(bounds)
    dim = len(lo)
    limit = limit or max(10, (n_bees * dim) // 2)
    evaluate = Evaluator(func, vectorized)

    pos = rng.uniform(lo, hi, (n_bees, dim))
    cost = evaluate(pos)
    trials = np.zeros(n_bees, dtype=int)
    history = np.empty(max_iter)
    pops: list[np.ndarray] = []

    def explore(idx: np.ndarray) -> None:
        """Perturb sources ``idx`` in one dimension each and keep improvements."""
        partners = rng.integers(0, n_bees - 1, len(idx))
        partners += partners >= idx  # partner != self
        dims = rng.integers(0, dim, len(idx))
        phi = rng.uniform(-1, 1, len(idx))
        cand = pos[idx].copy()
        rows = np.arange(len(idx))
        cand[rows, dims] += phi * (pos[idx, dims] - pos[partners, dims])
        cand = np.clip(cand, lo, hi)
        cand_cost = evaluate(cand)
        for j, i in enumerate(idx):  # sequential greedy step handles repeated indices
            if cand_cost[j] < cost[i]:
                pos[i], cost[i], trials[i] = cand[j], cand_cost[j], 0
            else:
                trials[i] += 1

    for it in range(max_iter):
        explore(np.arange(n_bees))  # employed bees

        fit = _fitness(cost)  # onlooker bees
        explore(rng.choice(n_bees, size=n_bees, p=fit / fit.sum()))

        worn = np.flatnonzero(trials > limit)  # scout bees
        if worn.size:
            i = worn[np.argmax(trials[worn])]  # one scout per cycle, as in the original
            pos[i] = rng.uniform(lo, hi)
            cost[i] = evaluate(pos[i : i + 1])[0]
            trials[i] = 0

        history[it] = evaluate.best_f
        if record_population:
            pops.append(pos.copy())
        if callback:
            callback(it, evaluate.best_f)

    return OptimizeResult(
        x=evaluate.best_x, fun=evaluate.best_f, nfev=evaluate.nfev, nit=max_iter,
        history=history, algorithm="ABC", populations=pops,
    )

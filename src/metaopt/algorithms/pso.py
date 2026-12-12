"""Particle Swarm Optimisation (Kennedy & Eberhart, 1995) with constriction coefficients.

Each particle remembers its own best position; the swarm shares the global best.
Velocities blend inertia, attraction to the personal best and attraction to the
global best. The default coefficients (w=0.7298, c1=c2=1.49618) are Clerc and
Kennedy's constriction values, which converge reliably without velocity tuning.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..base import Evaluator, OptimizeResult, check_bounds


def particle_swarm(
    func: Callable,
    bounds,
    n_particles: int = 40,
    max_iter: int = 200,
    w: float = 0.7298,
    c1: float = 1.49618,
    c2: float = 1.49618,
    seed: int | None = None,
    vectorized: bool = False,
    record_population: bool = False,
    callback: Callable[[int, float], None] | None = None,
) -> OptimizeResult:
    """Minimise ``func`` within box ``bounds`` with Particle Swarm Optimisation.

    Args:
        func: Objective. Takes one vector, or a ``(n, d)`` batch if ``vectorized``.
        bounds: Sequence of ``(low, high)`` per dimension.
        n_particles: Swarm size.
        max_iter: Number of iterations.
        w: Inertia weight.
        c1: Cognitive coefficient (pull towards the particle's own best).
        c2: Social coefficient (pull towards the swarm's best).
        seed: Random seed.
        vectorized: Whether ``func`` accepts a batch of candidates.
        record_population: Keep every iteration's positions.
        callback: Called as ``callback(iteration, best_cost)``.
    """
    rng = np.random.default_rng(seed)
    lo, hi = check_bounds(bounds)
    dim = len(lo)
    vmax = 0.2 * (hi - lo)
    evaluate = Evaluator(func, vectorized)

    x = rng.uniform(lo, hi, (n_particles, dim))
    v = rng.uniform(-vmax, vmax, (n_particles, dim))
    f = evaluate(x)
    pbest, pbest_f = x.copy(), f.copy()
    history = np.empty(max_iter)
    pops: list[np.ndarray] = []

    for it in range(max_iter):
        g = pbest[np.argmin(pbest_f)]
        r1, r2 = rng.random((2, n_particles, dim))
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (g - x)
        v = np.clip(v, -vmax, vmax)
        x = x + v
        # reflect particles that leave the box and reverse their velocity
        out = (x < lo) | (x > hi)
        x = np.clip(x, lo, hi)
        v[out] *= -0.5

        f = evaluate(x)
        better = f < pbest_f
        pbest[better], pbest_f[better] = x[better], f[better]

        history[it] = evaluate.best_f
        if record_population:
            pops.append(x.copy())
        if callback:
            callback(it, evaluate.best_f)

    return OptimizeResult(
        x=evaluate.best_x, fun=evaluate.best_f, nfev=evaluate.nfev, nit=max_iter,
        history=history, algorithm="PSO", populations=pops,
    )

"""Population-based optimisers sharing one interface: ``algo(func, bounds, ...)``."""

from __future__ import annotations

from collections.abc import Callable

from ..base import OptimizeResult
from .abc import artificial_bee_colony
from .de import differential_evolution
from .pso import particle_swarm

ALGORITHMS: dict[str, Callable[..., OptimizeResult]] = {
    "abc": artificial_bee_colony,
    "pso": particle_swarm,
    "de": differential_evolution,
}

NAMES = {"abc": "Artificial Bee Colony", "pso": "Particle Swarm", "de": "Differential Evolution"}

_POP_ARG = {"abc": "n_bees", "pso": "n_particles", "de": "pop_size"}


def minimize(
    func: Callable,
    bounds,
    method: str = "abc",
    population: int = 40,
    max_iter: int = 200,
    seed: int | None = None,
    **kwargs,
) -> OptimizeResult:
    """Minimise ``func`` with the chosen metaheuristic.

    Args:
        func: Objective function.
        bounds: ``[(low, high), ...]`` per dimension.
        method: ``"abc"``, ``"pso"`` or ``"de"``.
        population: Population size (bees / particles / individuals).
        max_iter: Number of iterations.
        seed: Random seed.
        **kwargs: Algorithm-specific options (see each algorithm's docstring).
    """
    key = method.lower()
    if key not in ALGORITHMS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(ALGORITHMS)}")
    kwargs[_POP_ARG[key]] = population
    return ALGORITHMS[key](func, bounds, max_iter=max_iter, seed=seed, **kwargs)


__all__ = [
    "ALGORITHMS", "NAMES", "artificial_bee_colony", "differential_evolution", "minimize",
    "particle_swarm",
]

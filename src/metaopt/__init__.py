"""metaopt - small, readable metaheuristic optimisers (ABC, PSO, DE) with a portfolio example."""

from .algorithms import (
    ALGORITHMS,
    artificial_bee_colony,
    differential_evolution,
    minimize,
    particle_swarm,
)
from .base import OptimizeResult
from .benchmarks import BENCHMARKS
from .portfolio import (
    RISK_MEASURES,
    PortfolioProblem,
    PortfolioResult,
    efficient_frontier,
    exact_min_variance,
    portfolio_risk,
)

__all__ = [
    "ALGORITHMS",
    "BENCHMARKS",
    "RISK_MEASURES",
    "OptimizeResult",
    "PortfolioProblem",
    "PortfolioResult",
    "artificial_bee_colony",
    "differential_evolution",
    "efficient_frontier",
    "exact_min_variance",
    "minimize",
    "particle_swarm",
    "portfolio_risk",
]
__version__ = "1.0.0"

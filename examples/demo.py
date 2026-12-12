"""Tour of metaopt in ~40 lines.  Run:  python examples/demo.py

1. minimise a hard test function with three algorithms and compare convergence;
2. build a minimum-CVaR stock portfolio from real prices and trace the efficient frontier.
Figures are written to ``demo_output/``.
"""

from pathlib import Path

from metaopt import BENCHMARKS, PortfolioProblem, efficient_frontier, minimize
from metaopt.datasets import load_sample_prices, to_returns
from metaopt.plotting import plot_convergence, plot_frontier, plot_landscape, plot_weights

out = Path("demo_output")
out.mkdir(exist_ok=True)

# 1) Rastrigin: a grid of local minima, global minimum 0 at the origin -----------------
rastrigin = BENCHMARKS["rastrigin"]
# equal budget: ABC evaluates twice per iteration, so PSO and DE get twice the iterations
runs = [minimize(rastrigin.func, rastrigin.bounds(10), m, max_iter=it, seed=1, vectorized=True)
        for m, it in (("abc", 300), ("pso", 600), ("de", 600))]
for r in runs:
    print(r)
plot_convergence(runs).savefig(out / "convergence.png", dpi=130)

swarm = minimize(rastrigin.func, rastrigin.bounds(2), "abc", population=30, max_iter=25, seed=3,
                 vectorized=True, record_population=True)
plot_landscape(rastrigin, swarm, step=5).savefig(out / "landscape.png", dpi=130)

# 2) Portfolio: 20 US stocks, daily returns 2015-2018 ------------------------------------
returns = to_returns(load_sample_prices())
problem = PortfolioProblem(returns, risk="cvar", alpha=0.95, max_weight=0.25)
best = problem.solve("abc", seed=0)
ann = best.annualized()
print(f"\nMinimum-CVaR portfolio: daily CVaR95 {best.risk:.4f}, "
      f"return {ann['return']:.1%}/yr, volatility {ann['volatility']:.1%}/yr")
print(best.weights[best.weights > 0.01].sort_values(ascending=False).round(3).to_string())
plot_weights(best.weights).savefig(out / "weights.png", dpi=130)

frontier = efficient_frontier(returns, "cvar", n_points=12, max_weight=0.25, seed=0)
plot_frontier(frontier, "CVaR 95%").savefig(out / "frontier.png", dpi=130)
print(f"\nSaved figures to {out}/")

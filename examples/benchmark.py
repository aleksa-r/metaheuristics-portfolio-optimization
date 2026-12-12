"""Reproducible benchmark behind the tables in the README.  Run:  python examples/benchmark.py

Part 1 - test functions: 10-D, 10 seeds, population 40 and an equal budget of ~24 000
         evaluations per run (ABC evaluates twice per iteration, so it gets 300 iterations
         and PSO / DE get 600).
Part 2 - real data: minimum-risk portfolios (max 25 % per stock) fitted on 2015-2016 daily
         returns and evaluated on 2017 - Apr 2018 returns the optimiser never saw.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from metaopt import BENCHMARKS, RISK_MEASURES, PortfolioProblem, minimize, portfolio_risk
from metaopt.datasets import load_sample_prices, to_returns
from metaopt.portfolio import exact_min_variance

SEEDS = range(10)


def bench_functions() -> pd.DataFrame:
    rows = []
    for name, b in BENCHMARKS.items():
        for method in ("abc", "pso", "de"):
            iters = 300 if method == "abc" else 600  # same number of evaluations
            vals = [minimize(b.func, b.bounds(10), method, 40, iters, seed=s, vectorized=True).fun
                    for s in SEEDS]
            rows.append({"function": name, "method": method.upper(), "median": np.median(vals)})
    table = pd.DataFrame(rows).pivot(index="function", columns="method", values="median")
    return table[["ABC", "PSO", "DE"]]


def bench_portfolio() -> pd.DataFrame:
    R = to_returns(load_sample_prices())
    train, test = R.loc[:"2016-12-31"], R.loc["2017-01-01":]
    ew = np.full(R.shape[1], 1 / R.shape[1])
    rows = []
    for risk in RISK_MEASURES:
        t = time.perf_counter()
        res = PortfolioProblem(train, risk, max_weight=0.25).solve("abc", seed=0)
        secs = time.perf_counter() - t
        w = res.weights.to_numpy()
        rows.append({
            "risk measure": risk,
            "train risk": res.risk,
            "test risk": portfolio_risk(test.to_numpy(), w, risk)[0],
            "test risk (equal weight)": portfolio_risk(test.to_numpy(), ew, risk)[0],
            "holdings > 1 %": int((w > 0.01).sum()),
            "seconds": secs,
        })
    # accuracy check against the exact solver
    exact = exact_min_variance(train, max_weight=0.25).to_numpy()
    heur = PortfolioProblem(train, "variance", max_weight=0.25).solve("abc", seed=0).weights.to_numpy()
    gap = portfolio_risk(train.to_numpy(), heur)[0] / portfolio_risk(train.to_numpy(), exact)[0] - 1
    print(f"ABC minimum-variance vs exact SLSQP: {gap:+.3%} volatility gap")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    print("Median best value over 10 seeds (10-D, ~24k evaluations; optimum = 0)\n")
    print(bench_functions().to_string(float_format=lambda v: f"{v:.2e}"))
    print("\nOut-of-sample portfolio risk (daily), trained 2015-16, tested 2017-18\n")
    print(bench_portfolio().to_string(index=False, float_format=lambda v: f"{v:.4f}"))

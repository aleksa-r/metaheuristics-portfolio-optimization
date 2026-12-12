"""Command line interface.

    metaopt bench --function rastrigin --dim 10 --runs 5
    metaopt portfolio --risk cvar --max-weight 0.25            # bundled sample data
    metaopt portfolio prices.csv --frontier 10 --out frontier.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .algorithms import ALGORITHMS, minimize
from .benchmarks import BENCHMARKS
from .datasets import load_prices, load_sample_prices, to_returns
from .portfolio import RISK_MEASURES, PortfolioProblem, efficient_frontier


def _bench(args) -> None:
    b = BENCHMARKS[args.function]
    rows = []
    for method in args.methods:
        vals = [
            minimize(b.func, b.bounds(args.dim), method, args.population, args.iterations,
                     seed=s, vectorized=True).fun
            for s in range(args.runs)
        ]
        rows.append({"method": method.upper(), "best": np.min(vals), "median": np.median(vals),
                     "worst": np.max(vals)})
    print(f"{b.name}, {args.dim}-D, {args.runs} runs x {args.iterations} iterations (lower is better)")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3e}"))


def _portfolio(args) -> None:
    prices = load_prices(args.prices) if args.prices else load_sample_prices()
    R = to_returns(prices)
    if args.frontier:
        f = efficient_frontier(R, args.risk, args.frontier, args.method, min_weight=args.min_weight,
                               max_weight=args.max_weight, max_iter=args.iterations, seed=args.seed)
        cols = ["target", "mean_return", "risk", "volatility", "efficient"]
        print(f[cols].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        if args.out:
            f.to_csv(args.out, index=False)
            print(f"saved {args.out}")
        return
    prob = PortfolioProblem(R, args.risk, min_weight=args.min_weight, max_weight=args.max_weight)
    res = prob.solve(args.method, max_iter=args.iterations, seed=args.seed)
    ann = res.annualized()
    print(f"Minimum-{args.risk} portfolio ({res.algorithm}) on {len(R)} periods x {prob.n} assets")
    print(f"  {args.risk}: {res.risk:.5f}   annualised return: {ann['return']:.1%}   "
          f"annualised volatility: {ann['volatility']:.1%}")
    w = res.weights[res.weights > 0.001].sort_values(ascending=False)
    print(w.to_string(float_format=lambda v: f"{v:.1%}"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="metaopt", description="Metaheuristic optimisation toolkit.")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="compare algorithms on a test function")
    b.add_argument("--function", choices=sorted(BENCHMARKS), default="rastrigin")
    b.add_argument("--dim", type=int, default=10)
    b.add_argument("--runs", type=int, default=5)
    b.add_argument("--iterations", type=int, default=300)
    b.add_argument("--population", type=int, default=40)
    b.add_argument("--methods", nargs="+", choices=sorted(ALGORITHMS), default=sorted(ALGORITHMS))
    b.set_defaults(func=_bench)

    q = sub.add_parser("portfolio", help="minimum-risk portfolio or efficient frontier")
    q.add_argument("prices", nargs="?", help="CSV of prices (date column + one column per asset); "
                   "omit to use the bundled sample")
    q.add_argument("--risk", choices=RISK_MEASURES, default="variance")
    q.add_argument("--method", choices=sorted(ALGORITHMS), default="abc")
    q.add_argument("--min-weight", type=float, default=0.0)
    q.add_argument("--max-weight", type=float, default=1.0)
    q.add_argument("--iterations", type=int, default=200)
    q.add_argument("--frontier", type=int, metavar="N", help="trace N frontier points instead")
    q.add_argument("--out", help="save frontier to CSV")
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(func=_portfolio)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

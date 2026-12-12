# 🐝 metaopt: metaheuristic optimisation, readable and tested

[![CI](https://github.com/aleksa-r/metaheuristics-portfolio-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/aleksa-r/metaheuristics-portfolio-optimization/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://swarm-optimization-playground.streamlit.app)

Small, dependency-light implementations of three nature-inspired optimisers:

| algorithm | idea | reference |
|---|---|---|
| **Artificial Bee Colony** (ABC) | employed, onlooker and scout bees share and abandon food sources | Karaboga, 2005 |
| **Particle Swarm** (PSO) | particles follow their own and the flock's best position | Kennedy & Eberhart, 1995; Clerc & Kennedy, 2002 |
| **Differential Evolution** (DE) | new candidates from scaled differences of population members | Storn & Price, 1997 |

They share one interface. They also come with five classic test functions and an
end-to-end example: **mean-risk portfolio selection** with four risk measures, run on
real stock prices. A web app lets anyone watch the swarms search and try the portfolio
builder without writing code.

**▶ Try it online, no installation: [swarm-optimization-playground.streamlit.app](https://swarm-optimization-playground.streamlit.app)**

![Algorithm playground](docs/app_playground.png)

## Quick start

```bash
git clone https://github.com/aleksa-r/metaheuristics-portfolio-optimization.git
cd metaheuristics-portfolio-optimization
pip install -e ".[app]"            # or: conda env create -f environment.yml
streamlit run app/streamlit_app.py # web app
python examples/demo.py            # scripted tour, writes figures to demo_output/
```

### Python

```python
import numpy as np
from metaopt import minimize

def himmelblau(x):
    return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2

result = minimize(himmelblau, bounds=[(-5, 5), (-5, 5)], method="abc", seed=0)
print(result)        # ABC: f(x*)=... after 200 iterations / ... evaluations
print(result.x)      # one of the four minima, here [-2.805  3.131]
```

Objectives can be scalar (`f(x) -> float`) or vectorised over a population
(`f(X) -> array`, pass `vectorized=True`), which is much faster for numpy-friendly problems.

### Portfolio example

```python
from metaopt import PortfolioProblem, efficient_frontier
from metaopt.datasets import load_sample_prices, to_returns

returns = to_returns(load_sample_prices())             # 20 US stocks, 2015-2018
best = PortfolioProblem(returns, risk="cvar", max_weight=0.25).solve("abc", seed=0)
print(best.weights.sort_values(ascending=False).head())
frontier = efficient_frontier(returns, risk="cvar", n_points=12, max_weight=0.25)
```

Risk measures: `variance` (Markowitz), `semivar` (downside deviation), `mad`
(Konno–Yamazaki mean absolute deviation) and `cvar` (Rockafellar–Uryasev expected
shortfall). Weights are long-only, sum to 1 and can be capped. A minimum-return target
is handled with a penalty, and every candidate is mapped to a feasible portfolio by an
exact projection onto the capped simplex.

### Command line

```bash
metaopt bench --function rastrigin --dim 10 --runs 5
metaopt portfolio --risk cvar --max-weight 0.25          # bundled sample data
metaopt portfolio my_prices.csv --frontier 10 --out frontier.csv
```

![Portfolio builder](docs/app_portfolio.png)

## Results on public data

All numbers come from `python examples/benchmark.py` and are reproducible offline.

**Test functions** (10-D, median of 10 seeds, equal budget of ~24 000 evaluations per run, optimum = 0):

| function | ABC | PSO | DE |
|---|---|---|---|
| sphere | 1.6e-13 | **6.0e-31** | 3.9e-12 |
| ackley | 4.2e-05 | **7.6e-15** | 3.7e-05 |
| griewank | **8.7e-03** | 7.3e-02 | 5.0e-01 |
| rastrigin | **8.8e-08** | 8.5e+00 | 3.1e+01 |
| rosenbrock | 5.4e-01 | 1.6e+00 | **2.0e-03** |

There is no single winner, which is the point of having several. ABC's scouts make it very
good on rugged, multimodal landscapes (Rastrigin, Griewank). PSO converges fastest on smooth
bowls. DE follows narrow valleys (Rosenbrock) best.

**Real stock data:** daily returns of 20 large US stocks, Jan 2015 – Apr 2018.

* *Accuracy.* For minimum variance, which has an exact answer, ABC lands within
  **0.4 %** of the SciPy SLSQP optimum in about 0.2 s.
* *Out of sample.* Portfolios were fitted on 2015–16 (max 25 % per stock) and evaluated on
  2017–18 data they never saw:

| risk measure | train (daily) | test (daily) | test, equal-weight portfolio |
|---|---|---|---|
| variance | 0.0082 | **0.0073** | 0.0092 |
| semivar | 0.0057 | **0.0056** | 0.0068 |
| mad | 0.0062 | **0.0050** | 0.0065 |
| cvar | 0.0166 | **0.0194** | 0.0229 |

  Every optimised portfolio stayed less risky than the naive 1/N portfolio on unseen data,
  by 15–25 %.

<p align="center">
  <img src="docs/convergence.png" width="49%"> <img src="docs/frontier.png" width="49%">
</p>

## Data

| dataset | used for | source / licence |
|---|---|---|
| `src/metaopt/data/sample_prices.csv` | examples, tests, app | Daily adjusted closes (Yahoo Finance) of 20 US stocks, 2015-01-02 → 2018-04-11, taken from the [PyPortfolioOpt](https://github.com/robertmartin8/PyPortfolioOpt) test resources (MIT) |
| any ticker list | your own experiments | `metaopt.datasets.download_prices([...], start)` via `yfinance` (`pip install -e ".[yahoo]"`) |
| your CSV | CLI and app | first column dates, one price column per asset |

## Project layout

```
src/metaopt/
    algorithms/   abc.py, pso.py, de.py and a common minimize()
    base.py       result object, bounds, evaluation counting
    benchmarks.py sphere, rastrigin, rosenbrock, ackley, griewank
    portfolio.py  risk measures, capped-simplex projection, frontier, exact reference
    datasets.py   sample data, CSV and Yahoo loaders
    plotting.py   convergence, landscapes, frontier, weights
    cli.py        `metaopt` command
app/streamlit_app.py   web app
examples/              demo.py (tour), benchmark.py (tables above)
tests/                 26 tests incl. comparison with the exact solver and a headless app test
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest
```

## Notes

* This started as a Python port of an ABC portfolio optimiser. The rewrite fixes two issues
  in the original: the CVaR objective returned the *negative* tail mean, so minimising it
  rewarded worse tails; and the fitness transform `exp(-cost/mean)` broke for negative
  costs (it now uses Karaboga's fitness).
* Educational and research code. Historical returns do not predict future returns, and
  nothing here is investment advice.

## License

[MIT](LICENSE)

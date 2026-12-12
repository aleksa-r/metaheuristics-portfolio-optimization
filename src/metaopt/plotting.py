"""Matplotlib helpers for convergence curves, search landscapes and frontiers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import OptimizeResult
from .benchmarks import Benchmark

COLORS = {"ABC": "#d08770", "PSO": "#5e81ac", "DE": "#a3be8c"}


def plot_convergence(results: list[OptimizeResult], ax=None, log: bool = True):
    """Best cost per iteration for one or more runs."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    for r in results:
        y = np.maximum(r.history, 1e-16) if log else r.history
        ax.plot(y, label=r.algorithm, color=COLORS.get(r.algorithm), lw=2)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("best cost")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.figure.tight_layout()
    return ax.figure


def plot_landscape(bench: Benchmark, result: OptimizeResult | None = None, step: int = -1, ax=None):
    """Contour of a 2-D benchmark with (optionally) a population snapshot on top."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5))
    g = np.linspace(bench.low, bench.high, 300)
    X, Y = np.meshgrid(g, g)
    Z = bench.func(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
    ax.contourf(X, Y, np.log1p(Z), levels=40, cmap="Blues_r")
    ax.plot(bench.optimum, bench.optimum, marker="*", ms=16, color="gold", mec="k", label="global minimum")
    if result is not None and result.populations:
        P = result.populations[step]
        ax.scatter(P[:, 0], P[:, 1], s=18, c=COLORS.get(result.algorithm, "C3"), ec="k", lw=0.4,
                   label=f"{result.algorithm} population")
    ax.set_title(bench.name, loc="left")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.figure.tight_layout()
    return ax.figure


def plot_frontier(frontier: pd.DataFrame, risk_label: str = "risk", ax=None, periods: int = 252):
    """Efficient frontier (annualised return vs. chosen risk measure)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    f = frontier.sort_values("risk")
    eff = f[f["efficient"]]
    ax.plot(f["risk"], f["mean_return"] * periods, "o", color="#bbb", label="dominated")
    ax.plot(eff["risk"], eff["mean_return"] * periods, "o-", color="#bf616a", lw=2, label="efficient")
    ax.set_xlabel(f"{risk_label} (daily)")
    ax.set_ylabel("expected return (annualised)")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.figure.tight_layout()
    return ax.figure


def plot_weights(weights: pd.Series, ax=None, min_show: float = 0.005):
    """Horizontal bar chart of portfolio weights."""
    import matplotlib.pyplot as plt

    w = weights[weights > min_show].sort_values()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, max(2.5, 0.35 * len(w))))
    ax.barh(w.index, w.values, color="#5e81ac")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("weight")
    ax.spines[["top", "right"]].set_visible(False)
    ax.figure.tight_layout()
    return ax.figure

"""metaopt web app - run with:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaopt import BENCHMARKS, RISK_MEASURES, PortfolioProblem, efficient_frontier, minimize  # noqa: E402
from metaopt.algorithms import NAMES  # noqa: E402
from metaopt.datasets import load_prices, load_sample_prices, to_returns  # noqa: E402
from metaopt.plotting import plot_convergence, plot_frontier, plot_landscape, plot_weights  # noqa: E402

st.set_page_config(page_title="Swarm Optimisation Playground", page_icon="🐝", layout="wide")
st.title("🐝 Swarm Optimisation Playground")
st.write(
    "See how nature-inspired algorithms (**bee colonies**, **bird flocks** and **evolution**) "
    "search for the best answer, then use them to build a low-risk stock portfolio."
)

SHORT = {"variance": "Volatility", "semivar": "Downside volatility", "mad": "Mean abs. deviation",
         "cvar": "CVaR 95%"}
RISK_LABELS = {
    "variance": "Volatility (standard deviation)",
    "semivar": "Downside volatility (only losses count)",
    "mad": "Mean absolute deviation",
    "cvar": "CVaR: average loss on the worst 5% of days",
}

tab_bench, tab_port = st.tabs(["🎯 Algorithm playground", "📈 Portfolio builder"])

# --------------------------------------------------------------------------- playground
with tab_bench:
    c1, c2, c3 = st.columns(3)
    fname = c1.selectbox("Landscape", list(BENCHMARKS), index=1,
                         help="Test functions with a known best point (the gold star).")
    algos = c2.multiselect("Algorithms", list(NAMES), default=list(NAMES), format_func=NAMES.get)
    iters = c3.slider("Iterations", 10, 300, 80, 10)
    st.caption(BENCHMARKS[fname].description)

    bench = BENCHMARKS[fname]
    results = [
        minimize(bench.func, bench.bounds(2), a, population=30, max_iter=iters, seed=1,
                 vectorized=True, record_population=True)
        for a in algos
    ]
    if results:
        step = st.slider("Show the swarm at iteration", 1, iters, min(10, iters),
                         help="Drag to watch the population close in on the minimum.")
        cols = st.columns(len(results))
        for col, r in zip(cols, results, strict=True):
            col.pyplot(plot_landscape(bench, r, step - 1), use_container_width=True)
            col.metric(NAMES[r.algorithm.lower()], f"{r.history[step - 1]:.2e}", help="best cost so far")

        st.subheader("Harder version: the same landscape in 10 dimensions")
        hard = [minimize(bench.func, bench.bounds(10), a, population=40, max_iter=iters, seed=1,
                         vectorized=True) for a in algos]
        st.pyplot(plot_convergence(hard), use_container_width=False)

# ---------------------------------------------------------------------------- portfolio
with tab_port:
    st.info("Educational tool. Past returns do not predict future returns; this is not investment advice.",
            icon="ℹ️")
    src = st.radio("Price data", ["Sample: 20 US stocks, 2015-2018", "Upload my own CSV"], horizontal=True)
    if src.startswith("Upload"):
        up = st.file_uploader("CSV with a date column and one price column per asset", type="csv")
        if up is None:
            st.stop()
        prices = load_prices(up)
    else:
        prices = load_sample_prices()

    assets = st.multiselect("Assets", list(prices.columns), default=list(prices.columns))
    if len(assets) < 2:
        st.warning("Pick at least two assets.")
        st.stop()
    R = to_returns(prices[assets])

    c1, c2, c3 = st.columns(3)
    risk = c1.selectbox("What counts as risk?", RISK_MEASURES, format_func=RISK_LABELS.get)
    method = c2.selectbox("Algorithm", list(NAMES), format_func=NAMES.get)
    max_w = c3.slider("Max weight per asset", max(0.05, round(1 / len(assets) + 0.01, 2)), 1.0, 0.30, 0.05)

    if st.button("Build portfolio", type="primary"):
        with st.spinner("Optimising..."):
            res = PortfolioProblem(R, risk, max_weight=max_w).solve(method, max_iter=200, seed=0)
            frontier = efficient_frontier(R, risk, n_points=10, method=method, max_weight=max_w,
                                          max_iter=120, seed=0)
        st.session_state["port"] = (res, frontier, risk)

    if "port" in st.session_state:
        res, frontier, risk_used = st.session_state["port"]
        ann = res.annualized()
        m1, m2, m3 = st.columns(3)
        m1.metric("Expected return (per year, historical)", f"{ann['return']:.1%}")
        m2.metric("Volatility (per year)", f"{ann['volatility']:.1%}")
        m3.metric(f"{SHORT[risk_used]} (daily)", f"{res.risk:.4f}")
        left, right = st.columns(2)
        left.markdown("**Lowest-risk portfolio**")
        left.pyplot(plot_weights(res.weights), use_container_width=True)
        right.markdown("**Efficient frontier**: best return for each level of risk")
        right.pyplot(plot_frontier(frontier, SHORT[risk_used]), use_container_width=True)
        table = pd.concat([res.weights.rename("weight")], axis=1)
        st.download_button("⬇️ Download weights (CSV)", table.to_csv(), "weights.csv", "text/csv")
        st.download_button("⬇️ Download frontier (CSV)", frontier.to_csv(index=False), "frontier.csv",
                           "text/csv")
    else:
        st.caption(f"{len(R)} daily returns × {R.shape[1]} assets loaded. Press **Build portfolio**.")

with st.expander("How do these algorithms work?"):
    st.markdown(
        """
        * **Artificial Bee Colony** - *employed* bees improve their own food source, *onlookers*
          revisit the best sources more often, and *scouts* abandon sources that stopped improving.
        * **Particle Swarm** - each particle is pulled towards the best spot it has seen and the
          best spot the whole flock has seen.
        * **Differential Evolution** - new candidates are built by adding the difference of two
          random members to a third, and kept only if they are better.

        None of them needs gradients, so they work on any objective you can compute, such as the
        portfolio risk measures here.
        """
    )

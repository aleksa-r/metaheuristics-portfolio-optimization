import numpy as np
import pandas as pd
import pytest

from metaopt import PortfolioProblem, PortfolioResult, efficient_frontier, exact_min_variance, portfolio_risk
from metaopt.cli import main
from metaopt.datasets import load_sample_prices, to_returns
from metaopt.portfolio import is_dominated, project_to_simplex


@pytest.fixture(scope="module")
def returns():
    return to_returns(load_sample_prices()).iloc[:, :8]


def test_sample_data_is_clean():
    p = load_sample_prices()
    assert p.shape[1] == 20 and len(p) > 800
    assert not p.isna().any().any()


def test_projection_properties():
    rng = np.random.default_rng(0)
    W = project_to_simplex(rng.normal(size=(50, 6)), 0.05, 0.4)
    assert np.allclose(W.sum(axis=1), 1)
    assert W.min() >= 0.05 - 1e-12 and W.max() <= 0.4 + 1e-12
    with pytest.raises(ValueError):
        project_to_simplex(np.ones((1, 3)), 0.0, 0.2)  # 3 x 0.2 < 1


def test_risk_measures_on_known_case():
    R = np.array([[0.01], [-0.02], [0.03], [-0.04]])
    w = np.array([[1.0]])
    assert portfolio_risk(R, w, "mad")[0] == pytest.approx(0.025)
    assert portfolio_risk(R, w, "cvar", alpha=0.75)[0] == pytest.approx(0.04)  # worst 1 of 4
    assert portfolio_risk(R, w, "variance")[0] == pytest.approx(np.std(R, ddof=1))


@pytest.mark.parametrize("method", ["abc", "pso", "de"])
def test_matches_exact_min_variance(returns, method):
    prob = PortfolioProblem(returns, "variance")
    exact = PortfolioResult.from_weights(prob, exact_min_variance(returns).values)
    heur = prob.solve(method, max_iter=150, seed=0)
    assert heur.volatility <= exact.volatility * 1.01  # within 1 % of the optimum
    assert heur.weights.sum() == pytest.approx(1)


def test_target_return_is_met(returns):
    prob = PortfolioProblem(returns, "cvar", target_return=None)
    lo = prob.solve(max_iter=80, seed=0).mean_return
    target = (lo + prob.max_return()) / 2
    r = PortfolioProblem(returns, "cvar", target_return=target).solve(max_iter=120, seed=0)
    assert r.mean_return >= target * 0.995


def test_weight_caps(returns):
    r = PortfolioProblem(returns, "mad", max_weight=0.2).solve(max_iter=60, seed=0)
    assert r.weights.max() <= 0.2 + 1e-9


def test_frontier_shape(returns):
    f = efficient_frontier(returns, "variance", n_points=5, max_iter=60)
    assert len(f) == 5 and f["efficient"].any()
    eff = f[f["efficient"]].sort_values("risk")
    assert eff["mean_return"].is_monotonic_increasing


def test_is_dominated():
    risk = np.array([1.0, 2.0, 2.0, 3.0])
    ret = np.array([1.0, 2.0, 1.5, 1.8])
    assert is_dominated(risk, ret).tolist() == [False, False, True, True]


def test_dataframe_and_array_inputs_agree(returns):
    a = PortfolioProblem(returns).objective(np.full((1, 8), 0.5))
    b = PortfolioProblem(returns.to_numpy()).objective(np.full((1, 8), 0.5))
    assert np.allclose(a, b)
    with pytest.raises(ValueError):
        PortfolioProblem(pd.DataFrame([[np.nan, 1.0]]))


def test_cli(capsys):
    assert main(["bench", "--function", "sphere", "--dim", "3", "--runs", "2", "--iterations", "20"]) == 0
    assert "ABC" in capsys.readouterr().out
    assert main(["portfolio", "--risk", "cvar", "--max-weight", "0.3", "--iterations", "30"]) == 0
    assert "annualised" in capsys.readouterr().out

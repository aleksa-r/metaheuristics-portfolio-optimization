import numpy as np
import pytest

from metaopt import BENCHMARKS, minimize
from metaopt.base import check_bounds


@pytest.mark.parametrize("method", ["abc", "pso", "de"])
def test_sphere_converges(method):
    b = BENCHMARKS["sphere"]
    r = minimize(b.func, b.bounds(5), method, max_iter=200, seed=0, vectorized=True)
    assert r.fun < 1e-3
    assert np.allclose(r.x, 0, atol=0.05)
    assert len(r.history) == 200
    assert np.all(np.diff(r.history) <= 1e-15)  # best-so-far never gets worse


@pytest.mark.parametrize("method", ["abc", "pso", "de"])
def test_reproducible_with_seed(method):
    b = BENCHMARKS["rastrigin"]
    a = minimize(b.func, b.bounds(3), method, max_iter=30, seed=42, vectorized=True)
    c = minimize(b.func, b.bounds(3), method, max_iter=30, seed=42, vectorized=True)
    assert a.fun == c.fun and np.array_equal(a.x, c.x)


@pytest.mark.parametrize("method", ["abc", "pso", "de"])
def test_scalar_objective_and_bounds_respected(method):
    calls = []

    def f(x):
        calls.append(1)
        return float(np.sum((x - 3) ** 2))  # optimum outside the box -> must stop at the edge

    r = minimize(f, [(-1, 1), (-1, 1)], method, population=10, max_iter=40, seed=0)
    assert np.all(r.x <= 1) and np.all(r.x >= -1)
    assert np.allclose(r.x, 1, atol=0.05)
    assert r.nfev == len(calls)


def test_abc_beats_random_search_on_rastrigin():
    b = BENCHMARKS["rastrigin"]
    r = minimize(b.func, b.bounds(10), "abc", max_iter=300, seed=1, vectorized=True)
    rng = np.random.default_rng(1)
    random_best = b.func(rng.uniform(b.low, b.high, (r.nfev, 10))).min()
    assert r.fun < random_best / 10


def test_record_population():
    b = BENCHMARKS["ackley"]
    r = minimize(b.func, b.bounds(2), "pso", population=12, max_iter=5, seed=0,
                 vectorized=True, record_population=True)
    assert len(r.populations) == 5 and r.populations[0].shape == (12, 2)


def test_bad_inputs():
    with pytest.raises(ValueError):
        check_bounds([(1, 0)])
    with pytest.raises(ValueError):
        minimize(lambda x: 0, [(0, 1)], method="nope")


def test_benchmark_optima_are_zero():
    for b in BENCHMARKS.values():
        x = np.full((1, 4), b.optimum)
        assert b.func(x)[0] == pytest.approx(0, abs=1e-12), b.name

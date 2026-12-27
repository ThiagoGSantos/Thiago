"""Mechanics tests for regimes, validation, forecasting, symbolic regression
and the adaptive layer. Synthetic data checks the code, not the market."""
import numpy as np
import pandas as pd
import pytest

from quantlab import adaptive, forecast, regimes, symreg, validate


def test_hmm_recovers_two_volatility_states_and_filter_is_causal():
    rng = np.random.default_rng(3)
    x = np.r_[rng.normal(0, 0.5, 400), rng.normal(0, 3.0, 400), rng.normal(0, 0.5, 400)]
    m = regimes.GaussianHMM(k=2, seed=1).fit(x[:, None])
    assert m.var[0, 0] < m.var[1, 0]
    p = m.filter(x[:, None])
    assert p[200:390, 1].mean() < 0.2 and p[500:790, 1].mean() > 0.8
    p_short = m.filter(x[:600, None])
    assert np.allclose(p_short, p[:600])      # adding future data never changes the past
    m2 = regimes.GaussianHMM.from_json(m.to_json())
    assert np.allclose(m2.filter(x[:50, None]), p[:50])


def test_dsr_penalizes_many_trials():
    rng = np.random.default_rng(0)
    x = rng.normal(0.05, 1, 500)
    assert validate.dsr(x, n_trials=1, var_trials=0.0) == pytest.approx(validate.psr(x))
    assert validate.dsr(x, n_trials=1000, var_trials=0.01) < validate.psr(x)


def test_ras_lower_bound_below_observed_and_pbo_range():
    rng = np.random.default_rng(1)
    R = rng.normal(0, 1, (500, 20))
    lb = validate.ras_sharpe_lower_bounds(R)
    assert np.all(lb < R.mean(0) / R.std(0, ddof=1))
    res = validate.pbo_cscv(R, n_blocks=8)
    assert 0 <= res["pbo"] <= 1 and res["n_splits"] == 70


def test_random_direction_pvalue_detects_edge():
    rng = np.random.default_rng(2)
    gross = np.abs(rng.normal(1, 1, 300)) * np.where(rng.random(300) < 0.65, 1, -1)
    assert validate.random_direction_pvalue(gross, np.full(300, 0.1)) < 0.05
    noise = rng.normal(0, 1, 300)
    assert validate.random_direction_pvalue(noise, np.zeros(300)) > 0.01


def test_bootstrap_months_goal_probability():
    daily = pd.Series(np.full(500, 300.0))
    r = validate.block_bootstrap_months(daily, goal=5000, n=200)
    assert r["p_goal"] == 1.0 and r["median"] == pytest.approx(6300)


def test_aci_tracks_target_coverage():
    rng = np.random.default_rng(4)
    s = forecast.ACIState(alpha=0.2, gamma=0.02)
    misses = []
    for _ in range(2000):
        y = rng.normal(0, 1)
        lo, hi = s.interval(0.0)
        misses.append(y < lo or y > hi)
        s.update(0.0, y)
    assert abs(np.mean(misses[500:]) - 0.2) < 0.04
    assert forecast.ACIState.from_json(s.to_json()).alpha_t == s.alpha_t


def test_symreg_finds_planted_formula():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(800, 4))
    y = X[:, 1] * X[:, 2] + rng.normal(0, 0.1, 800)
    res = symreg.evolve(X, y, ["a", "b", "c", "d"], pop=200, gens=20, seed=0)
    assert res["fitness"] > 0.8 and "b" in res["formula"] and "c" in res["formula"]


def test_hedge_learns_and_persists(tmp_path):
    st = adaptive.HedgeState(["good", "bad"], eta=0.5, share=0.01, scale=100)
    days = pd.bdate_range("2025-01-01", periods=60)
    daily = pd.DataFrame({"good": 50.0, "bad": -50.0}, index=days)
    pnl = adaptive.follow_the_leader_replay(daily, st)
    assert st.best() == "good" and pnl.iloc[-10:].min() == 50.0
    st.save(tmp_path / "h.json")
    st2 = adaptive.HedgeState.load(tmp_path / "h.json")
    st2.update(days[-1], {"good": -1e6})           # same date again: ignored
    assert st2.weights == st.weights

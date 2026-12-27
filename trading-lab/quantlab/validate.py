"""Independent validation: statistics that charge a backtest for luck and
for the number of variants tried.

- PSR / DSR: Bailey & Lopez de Prado. Same formulas as ML4T ch. 16
  (12_dsr_validation.py); E[max SR] uses the Euler-Mascheroni approximation.
- RAS: Rademacher Anti-Serum lower bound (Paleologo 2024). The estimation
  term matches the reference code RSv618/rademacher-anti-serum ras.py:
  3*sqrt(2 ln(2/delta)/T) + sqrt(2 ln(2N/delta)/T).
- PBO: probability of backtest overfitting by CSCV (Bailey et al. 2017).
- Random-direction test: same trades, random side -> p-value of the total.
- Block bootstrap of daily PnL -> distribution of monthly PnL and of the
  chance that a month reaches a goal.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649015329


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else 0.0


def psr(x: np.ndarray, benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe ratio at the native frequency of x."""
    x = np.asarray(x, float)
    n = len(x)
    sr = sharpe(x)
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    v = 1 - g3 * sr + (g4 - 1) / 4 * sr**2
    return float(stats.norm.cdf((sr - benchmark) * math.sqrt(max(n - 1, 1)) / math.sqrt(max(v, 1e-12))))


def expected_max_sharpe(var_trials: float, n_trials: int) -> float:
    if n_trials <= 1 or var_trials <= 0:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return float(math.sqrt(var_trials) * ((1 - EULER) * z1 + EULER * z2))


def dsr(x: np.ndarray, n_trials: int, var_trials: float) -> float:
    """Deflated Sharpe ratio: PSR against the expected max Sharpe of n_trials
    zero-skill variants whose Sharpe ratios have variance var_trials (native units)."""
    return psr(x, benchmark=expected_max_sharpe(var_trials, n_trials))


def rademacher_complexity(R: np.ndarray, n_sims: int = 2000, seed: int = 0) -> float:
    """R: T x N matrix of per-period standardized returns of N candidates."""
    rng = np.random.default_rng(seed)
    T = R.shape[0]
    s = rng.choice([-1.0, 1.0], size=(n_sims, T))
    return float(np.mean(np.max(s @ R, axis=1)) / T)


def ras_sharpe_lower_bounds(R: np.ndarray, delta: float = 0.05, n_sims: int = 2000, seed: int = 0) -> np.ndarray:
    """Per-period Sharpe lower bounds for every candidate column of R (raw returns)."""
    Z = R / R.std(axis=0, ddof=1)
    T, N = Z.shape
    rc = rademacher_complexity(Z, n_sims, seed)
    err = 3 * math.sqrt(2 * math.log(2 / delta) / T) + math.sqrt(2 * math.log(2 * N / delta) / T)
    return Z.mean(axis=0) - 2 * rc - err


def pbo_cscv(M: np.ndarray, n_blocks: int = 10) -> dict:
    """CSCV probability of backtest overfitting. M: T x N daily PnL of N variants."""
    T, N = M.shape
    blocks = np.array_split(np.arange(T), n_blocks)
    logits = []
    for train in itertools.combinations(range(n_blocks), n_blocks // 2):
        tr = np.concatenate([blocks[i] for i in train])
        te = np.concatenate([blocks[i] for i in range(n_blocks) if i not in train])
        s_tr = M[tr].mean(0) / (M[tr].std(0, ddof=1) + 1e-12)
        s_te = M[te].mean(0) / (M[te].std(0, ddof=1) + 1e-12)
        best = int(np.argmax(s_tr))
        rank = stats.rankdata(s_te)[best] / (N + 1)
        logits.append(math.log(rank / (1 - rank)))
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "n_splits": len(logits), "median_logit": float(np.median(logits))}


def random_direction_pvalue(gross: np.ndarray, cost: np.ndarray, n: int = 5000, seed: int = 0) -> float:
    """Share of random-side versions of the same trades that do at least as well."""
    rng = np.random.default_rng(seed)
    gross, cost = np.asarray(gross, float), np.asarray(cost, float)
    obs = (gross - cost).sum()
    sides = rng.choice([-1.0, 1.0], size=(n, len(gross)))
    sims = (sides * np.abs(gross)[None] * np.sign(gross)[None] - cost[None]).sum(1)
    return float((np.sum(sims >= obs) + 1) / (n + 1))


def block_bootstrap_months(daily: pd.Series, goal: float, n: int = 5000, block: int = 5, days_per_month: int = 21,
                           seed: int = 0) -> dict:
    """Stationary-ish block bootstrap of daily PnL into synthetic months."""
    rng = np.random.default_rng(seed)
    x = daily.to_numpy(float)
    T = len(x)
    if T < block * 2:
        return {}
    nb = math.ceil(days_per_month / block)
    starts = rng.integers(0, T - block, size=(n, nb))
    months = np.array([np.concatenate([x[s:s + block] for s in row])[:days_per_month].sum() for row in starts])
    return {"p_goal": float((months >= goal).mean()), "median": float(np.median(months)),
            "p05": float(np.quantile(months, 0.05)), "p95": float(np.quantile(months, 0.95)),
            "p_loss": float((months < 0).mean())}


def walk_forward_splits(dates: pd.DatetimeIndex, test: str = "Y", min_train_days: int = 250):
    """Yield (train_dates, test_dates) with expanding training windows."""
    dates = pd.DatetimeIndex(sorted(dates))
    periods = dates.to_period(test)
    for p in periods.unique():
        te = dates[periods == p]
        tr = dates[dates < te.min()]
        if len(tr) >= min_train_days:
            yield tr, te

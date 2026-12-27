"""Regime detection without look-ahead.

GaussianHMM: diagonal-Gaussian hidden Markov model fitted by EM
(Baum-Welch with scaling) on a TRAINING window; `filter` then runs the
forward recursion only (P(state_t | obs_1..t)), never the smoother, so a
regime label for day t uses nothing after day t. This mirrors the filtered
probabilities in ML4T ch. 9 (11_hmm_regimes.py); the code is our own.

States are re-ordered by the emission variance of the first feature, so
state 0 is always the calmest one.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd


class GaussianHMM:
    def __init__(self, k: int = 2, n_iter: int = 200, tol: float = 1e-6, seed: int = 0, min_var: float = 1e-6):
        self.k, self.n_iter, self.tol, self.seed, self.min_var = k, n_iter, tol, seed, min_var

    def _logb(self, X):
        d = X[:, None, :] - self.mu[None]
        return -0.5 * (np.log(2 * np.pi * self.var)[None].sum(-1) + (d * d / self.var[None]).sum(-1))

    def fit(self, X: np.ndarray) -> "GaussianHMM":
        X = np.asarray(X, float)
        n, p = X.shape
        rng = np.random.default_rng(self.seed)
        q = np.quantile(X[:, 0], np.linspace(0.1, 0.9, self.k))
        self.mu = np.tile(X.mean(0), (self.k, 1))
        self.mu[:, 0] = q
        self.mu += rng.normal(0, 1e-3, self.mu.shape) * X.std(0)
        self.var = np.tile(X.var(0) + self.min_var, (self.k, 1))
        self.A = np.full((self.k, self.k), 0.1 / max(self.k - 1, 1))
        np.fill_diagonal(self.A, 0.9)
        self.pi = np.full(self.k, 1.0 / self.k)
        prev = -np.inf
        for _ in range(self.n_iter):
            B = np.exp(self._logb(X) - self._logb(X).max(1, keepdims=True))
            shift = self._logb(X).max(1)
            alpha, c = np.zeros((n, self.k)), np.zeros(n)
            alpha[0] = self.pi * B[0]
            c[0] = alpha[0].sum(); alpha[0] /= c[0]
            for t in range(1, n):
                alpha[t] = (alpha[t - 1] @ self.A) * B[t]
                c[t] = alpha[t].sum(); alpha[t] /= c[t]
            beta = np.ones((n, self.k))
            for t in range(n - 2, -1, -1):
                beta[t] = (self.A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
            gamma = alpha * beta
            gamma /= gamma.sum(1, keepdims=True)
            xi = np.zeros((self.k, self.k))
            for t in range(n - 1):
                m = alpha[t][:, None] * self.A * (B[t + 1] * beta[t + 1])[None]
                xi += m / m.sum()
            self.pi = gamma[0]
            self.A = xi / xi.sum(1, keepdims=True)
            w = gamma.sum(0)[:, None]
            self.mu = (gamma.T @ X) / w
            self.var = (gamma.T @ (X * X)) / w - self.mu**2 + self.min_var
            ll = np.log(c).sum() + shift.sum()
            if ll - prev < self.tol:
                break
            prev = ll
        order = np.argsort(self.var[:, 0])
        self.mu, self.var, self.pi = self.mu[order], self.var[order], self.pi[order]
        self.A = self.A[np.ix_(order, order)]
        self.loglik = float(prev)
        return self

    def filter(self, X: np.ndarray, p0: np.ndarray | None = None) -> np.ndarray:
        """Forward-filtered state probabilities, one row per observation."""
        X = np.asarray(X, float)
        lb = self._logb(X)
        B = np.exp(lb - lb.max(1, keepdims=True))
        out = np.zeros((len(X), self.k))
        a = (self.pi if p0 is None else p0) * B[0]
        out[0] = a / a.sum()
        for t in range(1, len(X)):
            a = (out[t - 1] @ self.A) * B[t]
            out[t] = a / a.sum()
        return out

    def to_json(self) -> str:
        return json.dumps({k: getattr(self, k).tolist() for k in ("mu", "var", "A", "pi")} | {"k": self.k})

    @classmethod
    def from_json(cls, s: str) -> "GaussianHMM":
        d = json.loads(s)
        m = cls(k=d["k"])
        for key in ("mu", "var", "A", "pi"):
            setattr(m, key, np.array(d[key]))
        return m


def daily_features(days: dict) -> pd.DataFrame:
    """One row per session, built from that session's own bars:
    ret = log(close/prev close), lrange = log(high/low), gap = log(open/prev close).
    Use .shift(1) before feeding a decision made at the next session's open."""
    rows = []
    prev = None
    for d in sorted(days):
        g = days[d]
        o, h, l, c = g["open"].iloc[0], g["high"].max(), g["low"].min(), g["close"].iloc[-1]
        rows.append(dict(date=d, ret=np.log(c / prev) if prev else np.nan, lrange=np.log(h / l),
                         gap=np.log(o / prev) if prev else np.nan, oc=np.log(c / o)))
        prev = c
    return pd.DataFrame(rows).set_index("date")


def walk_forward_regimes(feat: pd.DataFrame, cols=("lrange", "ret"), k: int = 2, train_days: int = 500,
                         refit_every: int = 21, seed: int = 0) -> pd.DataFrame:
    """Rolling-refit HMM. Probabilities for day t use features up to day t-1
    (the decision is taken at day t's open). Returns P(state) per day."""
    X = feat[list(cols)].shift(1)
    if "lrange" in cols:
        X["lrange"] = np.log(X["lrange"].clip(lower=1e-6))
    X = X.dropna()
    out = pd.DataFrame(index=X.index, columns=[f"p{i}" for i in range(k)], dtype=float)
    model, last_fit, p_prev = None, -10**9, None
    vals = X.to_numpy()
    mu, sd = None, None
    for i in range(train_days, len(X)):
        if i - last_fit >= refit_every or model is None:
            tr = vals[i - train_days:i]
            mu, sd = tr.mean(0), tr.std(0) + 1e-12
            model = GaussianHMM(k=k, seed=seed).fit((tr - mu) / sd)
            p_prev = model.filter((tr - mu) / sd)[-1]
            last_fit = i
        x = ((vals[i] - mu) / sd)[None]
        lb = model._logb(x)[0]
        a = (p_prev @ model.A) * np.exp(lb - lb.max())
        p_prev = a / a.sum()
        out.iloc[i] = p_prev
    return out.dropna()

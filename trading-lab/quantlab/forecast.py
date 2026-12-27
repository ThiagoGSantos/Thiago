"""Probabilistic forecasting with honest timing.

One sample per session at a decision time T (e.g. 30 minutes after the
open). Features use bars up to T only; the label is the log return from the
NEXT bar's open to the session close (what a trade entered at T+1 earns).

Model: gradient-boosted quantile regression (sklearn HistGradientBoosting,
quantile loss) for the median, plus adaptive conformal inference (ACI,
Gibbs & Candes 2021) to turn it into an interval whose miss rate is
tracked online. Labels mature at the close, so the conformal state for
day t only uses days <= t-1 (same maturity rule as ML4T ch. 12,
11_conformal_gbm.py). The model is refit on an expanding window at the
start of each month: nothing from the month being predicted is used.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .strategies import minutes_from_open


def session_features(days: dict, decision_min: int = 30, regime: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features at decision_min after the open, label = log(close / next open)."""
    rows, keys = [], sorted(days)
    prev_close = prev_close_2 = None
    hist_ranges: list[float] = []
    for d in keys:
        g = days[d]
        m = minutes_from_open(g)
        upto = g[m < decision_min]
        after = g[m >= decision_min]
        if len(upto) < 2 or len(after) < 2:
            prev_close_2, prev_close = prev_close, float(g["close"].iloc[-1])
            continue
        o0 = float(g["open"].iloc[0])
        cT = float(upto["close"].iloc[-1])
        hiT, loT = float(upto["high"].max()), float(upto["low"].min())
        vol = upto["volume"].fillna(0).to_numpy(float)
        typ = ((upto["high"] + upto["low"] + upto["close"]) / 3).to_numpy(float)
        vwap = float((typ * np.where(vol > 0, vol, 1)).sum() / np.where(vol > 0, vol, 1).sum())
        avg_rng = float(np.mean(hist_ranges[-20:])) if hist_ranges else np.nan
        r = dict(date=d,
                 ret_open=np.log(cT / o0),
                 gap=np.log(o0 / prev_close) if prev_close else np.nan,
                 prev_ret=np.log(prev_close / prev_close_2) if prev_close and prev_close_2 else np.nan,
                 rng_T=np.log(hiT / loT),
                 rng_rel=np.log(hiT / loT) / avg_rng if avg_rng and avg_rng > 0 else np.nan,
                 pos_in_rng=(cT - loT) / (hiT - loT) if hiT > loT else 0.5,
                 dist_vwap=np.log(cT / vwap),
                 last_bar=np.log(cT / float(upto["open"].iloc[-1])),
                 avg_rng20=avg_rng,
                 dow=d.dayofweek,
                 label=np.log(float(after["close"].iloc[-1]) / float(after["open"].iloc[0])),
                 entry=float(after["open"].iloc[0]), exit=float(after["close"].iloc[-1]))
        rows.append(r)
        prev_close_2 = prev_close
        prev_close = float(g["close"].iloc[-1])
        hist_ranges.append(np.log(float(g["high"].max()) / float(g["low"].min())))
    df = pd.DataFrame(rows).set_index("date")
    if regime is not None:
        df = df.join(regime, how="left")
    return df


FEATURES = ["ret_open", "gap", "prev_ret", "rng_T", "rng_rel", "pos_in_rng", "dist_vwap", "last_bar", "avg_rng20", "dow"]


@dataclass
class ACIState:
    """Adaptive conformal state, persisted between runs."""
    alpha: float = 0.2
    gamma: float = 0.01
    alpha_t: float = 0.2
    window: int = 250
    scores: list = field(default_factory=list)

    def interval(self, pred: float) -> tuple[float, float]:
        if len(self.scores) < 20:
            return -np.inf, np.inf
        q = float(np.quantile(self.scores, min(1.0, max(0.0, 1 - self.alpha_t))))
        return pred - q, pred + q

    def update(self, pred: float, y: float) -> None:
        lo, hi = self.interval(pred)
        miss = float(y < lo or y > hi)
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.alpha - miss), 0.01, 0.5))
        self.scores = (self.scores + [abs(y - pred)])[-self.window:]

    def to_json(self) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def from_json(cls, s: str) -> "ACIState":
        return cls(**json.loads(s))


def walk_forward_quantile(df: pd.DataFrame, features: list[str], min_train: int = 250, seed: int = 0,
                          aci: ACIState | None = None) -> pd.DataFrame:
    """Monthly expanding refit; returns median prediction and ACI interval per day."""
    X, y = df[features], df["label"]
    out = pd.DataFrame(index=df.index, columns=["pred", "lo", "hi", "alpha_t"], dtype=float)
    aci = aci or ACIState()
    months = df.index.to_period("M")
    model = None
    for p in months.unique():
        te = df.index[months == p]
        tr = df.index[df.index < te.min()]
        if len(tr) < min_train:
            continue
        model = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_iter=200, learning_rate=0.05,
                                              max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                                              random_state=seed)
        model.fit(X.loc[tr], y.loc[tr])
        preds = model.predict(X.loc[te])
        for d, pr in zip(te, preds):
            lo, hi = aci.interval(pr)
            out.loc[d] = [pr, lo, hi, aci.alpha_t]
            aci.update(pr, float(y.loc[d]))   # label matures at today's close
    return out.dropna(subset=["pred"])

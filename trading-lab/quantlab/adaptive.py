"""Persistent adaptive learning over a set of experts (strategies).

Fixed-share Hedge (Herbster & Warmuth 1998): weights grow with each
expert's realized PAPER PnL and a small share alpha is spread back to all
experts every day, so the mix can move when the regime changes. Weights
are updated only with results of days that have finished, and the state
(weights, day count, last date, config) is saved to JSON after every
update, so learning continues across sessions and machines.

The ensemble decides direction by weighted vote; the independent risk
controller still has the last word on every order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class HedgeState:
    experts: list[str]
    eta: float = 0.5           # learning rate on scaled PnL
    share: float = 0.02        # fixed-share mixing toward uniform
    scale: float = 1.0         # PnL units per 1.0 of "loss"
    weights: list[float] = field(default_factory=list)
    days: int = 0
    last_date: str = ""

    def __post_init__(self):
        if not self.weights:
            self.weights = [1.0 / len(self.experts)] * len(self.experts)

    def update(self, date, pnl: dict[str, float]) -> None:
        """Feed one finished session; idempotent per date."""
        d = str(pd.Timestamp(date).date())
        if self.last_date and d <= self.last_date:
            return
        w = np.array(self.weights)
        g = np.array([pnl.get(e, 0.0) for e in self.experts]) / self.scale
        w = w * np.exp(self.eta * np.clip(g, -5, 5))
        w = w / w.sum()
        w = (1 - self.share) * w + self.share / len(w)
        self.weights, self.days, self.last_date = w.tolist(), self.days + 1, d

    def vote(self, positions: dict[str, float], threshold: float = 0.5) -> int:
        s = sum(wt * positions.get(e, 0.0) for e, wt in zip(self.experts, self.weights))
        return 1 if s > threshold else (-1 if s < -threshold else 0)

    def best(self) -> str:
        return self.experts[int(np.argmax(self.weights))]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.__dict__, indent=1))
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path) -> "HedgeState":
        return cls(**json.loads(Path(path).read_text()))


def follow_the_leader_replay(expert_daily: pd.DataFrame, state: HedgeState) -> pd.Series:
    """Replay history day by day: each day trade the expert with the highest
    weight from YESTERDAY's state, then update with today's results.
    Returns the realized daily PnL of the adaptive book (no look-ahead)."""
    out = {}
    for d, row in expert_daily.sort_index().iterrows():
        pick = state.best()
        out[d] = float(row.get(pick, 0.0))
        state.update(d, row.to_dict())
    return pd.Series(out)

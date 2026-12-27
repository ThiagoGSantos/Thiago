"""Strategy families. Each one sees only the current session's bars and
causal history prepared from EARLIER sessions; none sees risk limits.

- ORB: opening-range breakout (the 30-minute breakout registered on the Mac
  is ORB(offset_min=5, range_min=30, buffer=0.01, stop_mult=1.0, target_r=None,
  latest="14:00", min_range=0.05)).
- FixedOffset: entry at a fixed distance from the first price with a fixed
  stop/target (the PETR4 "0,52" rule is FixedOffset(0.52, stop=0.25, target=0.14)).
- NoiseArea: intraday momentum of Zarattini, Aziz & Barbon (2024), the
  "noise-area" setup the Mac session tested via ercentric46/blend-bot.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import Order


def minutes_from_open(day: pd.DataFrame) -> np.ndarray:
    t0 = day.index[0]
    return ((day.index - t0).total_seconds() / 60).to_numpy()


def hhmm_index(day: pd.DataFrame, hhmm: str) -> int:
    """Index of the last bar that STARTS before hhmm (entries allowed up to it)."""
    times = day.index.strftime("%H:%M")
    ok = np.where(times < hhmm)[0]
    return int(ok[-1]) if len(ok) else -1


@dataclass
class ORB:
    range_min: int = 30
    offset_min: int = 0
    buffer: float = 0.0
    stop_mult: float = 1.0          # stop distance = stop_mult * range from the entry
    target_r: float | None = None   # target = target_r * stop distance
    latest: str = "14:00"
    min_range: float = 0.0
    max_range: float = np.inf
    qty: float = 1.0
    sides: str = "both"             # both | long | short
    exit_at: str | None = None      # flat at the close of the last bar starting before this time
    name: str = "orb"

    def __call__(self, date, day: pd.DataFrame):
        m = minutes_from_open(day)
        rng = (m >= self.offset_min) & (m < self.offset_min + self.range_min)
        if rng.sum() == 0:
            return None
        start = int(np.where(rng)[0][-1]) + 1
        last = hhmm_index(day, self.latest)
        if start >= len(day) or last < start:
            return None
        hi = float(day["high"].values[rng].max())
        lo = float(day["low"].values[rng].min())
        r = hi - lo
        if not (self.min_range <= r <= self.max_range) or r <= 0:
            return None
        dist = self.stop_mult * r
        xb = hhmm_index(day, self.exit_at) if self.exit_at else None
        orders = []
        if self.sides in ("both", "long"):
            e = hi + self.buffer
            orders.append(Order(+1, "stop", e, start, last, e - dist,
                                None if self.target_r is None else e + self.target_r * dist, exit_bar=xb, qty=self.qty, tag=self.name, oco="orb"))
        if self.sides in ("both", "short"):
            e = lo - self.buffer
            orders.append(Order(-1, "stop", e, start, last, e + dist,
                                None if self.target_r is None else e - self.target_r * dist, exit_bar=xb, qty=self.qty, tag=self.name, oco="orb"))
        return orders


@dataclass
class FixedOffset:
    offset: float = 0.52
    stop: float = 0.25
    target: float | None = 0.14
    latest: str = "17:00"
    qty: float = 2500
    name: str = "fixed_offset"

    def __call__(self, date, day: pd.DataFrame):
        ref = float(day["open"].values[0])
        last = hhmm_index(day, self.latest)
        if last < 0:
            return None
        up, dn = ref + self.offset, ref - self.offset
        return [
            Order(+1, "stop", up, 0, last, up - self.stop, None if self.target is None else up + self.target, qty=self.qty, tag=self.name, oco="fo"),
            Order(-1, "stop", dn, 0, last, dn + self.stop, None if self.target is None else dn - self.target, qty=self.qty, tag=self.name, oco="fo"),
        ]


class NoiseArea:
    """Zarattini-Aziz-Barbon intraday momentum, decided at bar closes on a
    `check_min` grid, executed at the next open; flat at the close.

    sigma(k) = mean over the previous `lookback` sessions of |close_k/open - 1|
    at the same minutes-from-open k. Bounds use max/min(open, prev close).
    Long above the upper bound, short below the lower one; a long exits when
    price closes below max(upper, VWAP) at a check time (mirror for shorts).
    """

    def __init__(self, days: dict, lookback: int = 14, mult: float = 1.0, check_min: int = 30,
                 start_min: int = 30, latest: str = "17:00", use_vwap: bool = True, name: str = "noise"):
        self.lookback, self.mult, self.check_min, self.start_min = lookback, mult, check_min, start_min
        self.latest, self.use_vwap, self.name = latest, use_vwap, name
        keys = sorted(days)
        self.prev_close, self.sigma = {}, {}
        hist: list[pd.Series] = []
        for i, d in enumerate(keys):
            day = days[d]
            if i > 0:
                self.prev_close[d] = float(days[keys[i - 1]]["close"].values[-1])
            if len(hist) >= lookback:
                self.sigma[d] = pd.concat(hist[-lookback:], axis=1).mean(axis=1)
            m = minutes_from_open(day)
            mv = pd.Series(np.abs(day["close"].values / day["open"].values[0] - 1), index=m.round().astype(int))
            hist.append(mv[~mv.index.duplicated()])

    def __call__(self, date, day: pd.DataFrame):
        if date not in self.sigma or date not in self.prev_close:
            return None
        m = minutes_from_open(day).round().astype(int)
        sig = self.sigma[date].reindex(m).ffill().bfill().to_numpy() * self.mult
        o0 = float(day["open"].values[0])
        ub = max(o0, self.prev_close[date]) * (1 + sig)
        lb = min(o0, self.prev_close[date]) * (1 - sig)
        c = day["close"].to_numpy(float)
        typ = (day["high"] + day["low"] + day["close"]).to_numpy(float) / 3
        vol = np.nan_to_num(day["volume"].to_numpy(float), nan=1.0)
        vol = np.where(vol > 0, vol, 1.0)
        vwap = np.cumsum(typ * vol) / np.cumsum(vol)
        # decision at the close of the bar that ENDS on a check time
        bar_len = np.median(np.diff(m)) if len(m) > 1 else 1
        end_min = m + bar_len
        check = (end_min % self.check_min == 0) & (end_min >= self.start_min)
        last = hhmm_index(day, self.latest)
        pos, out = 0, np.zeros(len(day))
        for i in range(len(day)):
            if check[i]:
                if pos > 0 and c[i] < (max(ub[i], vwap[i]) if self.use_vwap else ub[i]):
                    pos = 0
                elif pos < 0 and c[i] > (min(lb[i], vwap[i]) if self.use_vwap else lb[i]):
                    pos = 0
                if pos == 0 and i <= last:
                    pos = 1 if c[i] > ub[i] else (-1 if c[i] < lb[i] else 0)
            out[i] = pos
        return out

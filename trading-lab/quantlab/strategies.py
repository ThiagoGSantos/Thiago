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


def atr(df: pd.DataFrame, n: int) -> np.ndarray:
    """Wilder ATR on a continuous intraday series (causal)."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    out = np.empty_like(tr)
    out[0] = tr[0]
    a = 1.0 / n
    for i in range(1, len(tr)):
        out[i] = out[i - 1] + a * (tr[i] - out[i - 1])
    return out


def ut_bot_trail(close: np.ndarray, atr_v: np.ndarray, key: float) -> np.ndarray:
    """UT Bot Alerts trailing stop (the public TradingView indicator's rule)."""
    n_loss = key * atr_v
    st = np.empty_like(close)
    st[0] = close[0] - n_loss[0]
    for i in range(1, len(close)):
        p, c, pc = st[i - 1], close[i], close[i - 1]
        if c > p and pc > p:
            st[i] = max(p, c - n_loss[i])
        elif c < p and pc < p:
            st[i] = min(p, c + n_loss[i])
        elif c > p:
            st[i] = c - n_loss[i]
        else:
            st[i] = c + n_loss[i]
    return st


class UTBot:
    """Position = side of the last UT Bot cross that happened TODAY after
    start_min; flat before the first cross and at the close. ATR and the
    trail run on the continuous series so the first bars of a day are not
    starved of history."""

    def __init__(self, bars: pd.DataFrame, key: float = 2.0, atr_n: int = 10, start_min: int = 15,
                 latest: str = "17:00", name: str = "utbot"):
        c = bars["close"].to_numpy(float)
        st = ut_bot_trail(c, atr(bars, atr_n), key)
        above = c > st
        cross = np.r_[0, np.diff(above.astype(int))]          # +1 buy cross, -1 sell cross
        self.cross = pd.Series(cross, index=bars.index)
        self.start_min, self.latest, self.name = start_min, latest, name

    def __call__(self, date, day: pd.DataFrame):
        cr = self.cross.reindex(day.index).fillna(0).to_numpy()
        m = minutes_from_open(day)
        last = hhmm_index(day, self.latest)
        pos, out = 0, np.zeros(len(day))
        for i in range(len(day)):
            if m[i] >= self.start_min and cr[i] != 0 and i <= last:
                pos = int(cr[i])
            out[i] = pos
        return out


class VWAPRevert:
    """Fade stretches from the session VWAP: short when the close is more than
    k session-ATRs above VWAP, long when below; exit at VWAP touch or close."""

    def __init__(self, k: float = 2.0, atr_n: int = 14, start_min: int = 30, latest: str = "16:00", name: str = "vwap_rev"):
        self.k, self.atr_n, self.start_min, self.latest, self.name = k, atr_n, start_min, latest, name

    def __call__(self, date, day: pd.DataFrame):
        c = day["close"].to_numpy(float)
        typ = ((day["high"] + day["low"] + day["close"]) / 3).to_numpy(float)
        vol = np.nan_to_num(day["volume"].to_numpy(float), nan=1.0)
        vol = np.where(vol > 0, vol, 1.0)
        vw = np.cumsum(typ * vol) / np.cumsum(vol)
        a = atr(day, self.atr_n)
        m = minutes_from_open(day)
        last = hhmm_index(day, self.latest)
        pos, out = 0, np.zeros(len(day))
        for i in range(len(day)):
            if pos > 0 and c[i] >= vw[i] or pos < 0 and c[i] <= vw[i]:
                pos = 0
            if pos == 0 and m[i] >= self.start_min and i <= last:
                if c[i] > vw[i] + self.k * a[i]:
                    pos = -1
                elif c[i] < vw[i] - self.k * a[i]:
                    pos = 1
            out[i] = pos
        return out


class OpeningRetest:
    """b3-quant-lab hypothesis 006 ("reteste da abertura"), re-implemented
    independently from its written rules (research/hypotheses/006):
    a morning excursion of >= exc*ADR away from the day's open, then a 5-min
    bar between 10:30 and 14:55 that touches the open and closes back on the
    excursion side -> enter at the next open; stop s*ADR beyond the open,
    target = the day's extreme so far; flat at the close; 1 trade a day.
    ADR = mean daily range of the previous 20 sessions.
    """

    def __init__(self, days: dict, s: float = 0.25, exc: float = 0.3, adr_n: int = 20, first_bar_by: str = "09:30",
                 window=("10:30", "14:55"), qty: float = 1, name: str = "retest"):
        self.s, self.exc, self.qty, self.name = s, exc, qty, name
        self.first_bar_by, self.window = first_bar_by, window
        keys = sorted(days)
        rng = pd.Series({d: float(days[d]["high"].max() - days[d]["low"].min()) for d in keys})
        self.adr = rng.rolling(adr_n).mean().shift(1).to_dict()

    def __call__(self, date, day: pd.DataFrame):
        adr = self.adr.get(date)
        if adr is None or not np.isfinite(adr) or day.index[0].strftime("%H:%M") > self.first_bar_by:
            return None
        o, h, l, c = (day[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        ab = o[0]
        hhmm = day.index.strftime("%H:%M")
        max_ant = np.r_[-np.inf, np.maximum.accumulate(h)[:-1]]
        min_ant = np.r_[np.inf, np.minimum.accumulate(l)[:-1]]
        max_day, min_day = np.maximum.accumulate(h), np.minimum.accumulate(l)
        for i in range(len(day) - 1):
            if not (self.window[0] <= hhmm[i] <= self.window[1]):
                continue
            up = max_ant[i] - ab >= self.exc * adr
            dn = ab - min_ant[i] >= self.exc * adr
            side = 1 if (up and not dn and l[i] <= ab < c[i]) else (-1 if (dn and not up and h[i] >= ab > c[i]) else 0)
            if side == 0:
                continue
            stop_d = (c[i] - ab) * side + self.s * adr
            tgt_d = (max_day[i] - c[i]) if side > 0 else (c[i] - min_day[i])
            if stop_d <= 0 or tgt_d <= 0:
                continue
            return [Order(side, "next_open", start=i + 1, stop_dist=stop_d, target_dist=tgt_d, qty=self.qty, tag=self.name)]
        return None

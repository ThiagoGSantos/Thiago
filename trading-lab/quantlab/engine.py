"""Bar-by-bar intraday simulator (paper only: nothing here can reach a broker).

Two ways to describe trades:

1. Bracket orders (`Order`): stop-entry or next-open entry, optional stop and
   target, forced exit at a bar's close. Orders sharing an `oco` group cancel
   each other when one fills; if two fill in the same bar the day is marked
   ambiguous and neither is taken.
2. Position targets (`simulate_positions`): an array of -1/0/+1 decided at
   each bar's CLOSE and executed at the NEXT bar's open. Nothing decided on a
   bar can trade inside that same bar, which removes look-ahead by design.

Intrabar order is unknown in OHLC data, so `mode` picks the convention:
  "worst": a bar that touches stop and target counts as the stop; in the
           entry bar the stop counts if touched, the target only if the bar
           CLOSES beyond it.
  "best":  the target wins every tie.
Gaps through a stop fill at the bar open (worse than the stop).
Every position is flat at the session's last bar close (day trade only).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .costs import CostModel


@dataclass
class Order:
    side: int                     # +1 buy, -1 sell short
    entry: str                    # "stop" or "next_open"
    level: float = np.nan         # trigger price for stop entries
    start: int = 0                # first bar index where the order is live
    expire: int | None = None     # last bar index where it may fill
    stop: float | None = None
    target: float | None = None
    exit_bar: int | None = None   # flat at this bar's close (default: last bar)
    qty: float = 1.0
    tag: str = ""
    oco: str | None = None
    stop_dist: float | None = None    # set instead of stop/target to place them relative to the
    target_dist: float | None = None  # raw fill price (b3-quant-lab convention)


def _resolve(o: Order, px: float) -> Order:
    if o.stop_dist is None and o.target_dist is None:
        return o
    from dataclasses import replace
    return replace(o, stop=None if o.stop_dist is None else px - o.side * o.stop_dist,
                   target=None if o.target_dist is None else px + o.side * o.target_dist)


TRADE_COLS = ["date", "tag", "side", "qty", "entry_time", "entry", "exit_time", "exit", "reason", "gross", "cost", "pnl"]


def _fill_bar(o: Order, op, hi, lo) -> tuple[int, float] | None:
    end = len(op) - 1 if o.expire is None else min(o.expire, len(op) - 1)
    if o.entry == "next_open":
        return (o.start, op[o.start]) if o.start <= end else None
    for i in range(o.start, end + 1):
        if o.side > 0 and hi[i] >= o.level:
            return i, max(op[i], o.level)
        if o.side < 0 and lo[i] <= o.level:
            return i, min(op[i], o.level)
    return None


def _run_bracket(o: Order, i: int, px: float, op, hi, lo, cl, mode: str, slip: float, entry_at_open: bool):
    """Walk an open position from fill bar i; return (exit_index, exit_price, reason)."""
    s = o.side
    last = len(op) - 1 if o.exit_bar is None else min(o.exit_bar, len(op) - 1)
    stp, tgt = o.stop, o.target
    for j in range(i, last + 1):
        if j > i:
            if stp is not None and (op[j] - stp) * s <= 0:
                return j, op[j] - s * slip, "gap_stop"
            if tgt is not None and (op[j] - tgt) * s >= 0:
                return j, op[j], "gap_target"
        hit_stop = stp is not None and ((lo[j] <= stp) if s > 0 else (hi[j] >= stp))
        hit_tgt = tgt is not None and ((hi[j] >= tgt) if s > 0 else (lo[j] <= tgt))
        if j == i and not entry_at_open and mode == "worst":
            hit_tgt = tgt is not None and (cl[j] - tgt) * s >= 0
        if hit_stop and hit_tgt:
            return (j, stp - s * slip, "stop") if mode == "worst" else (j, tgt, "target")
        if hit_stop:
            return j, stp - s * slip, "stop"
        if hit_tgt:
            return j, tgt, "target"
    return last, cl[last] - s * slip, "time"


def bar_path(o: float, h: float, l: float, c: float) -> list[float]:
    """Kandle's assumed path: open -> nearer extreme (high on a tie) -> other -> close."""
    return [o, h, l, c] if (h - o) <= (o - l) else [o, l, h, c]


def _cross(p0: float, p1: float, level: float) -> bool:
    return (p0 <= level <= p1) or (p1 <= level <= p0)


def _simulate_path(day: pd.DataFrame, orders: list[Order], cost: CostModel) -> list[dict]:
    """Path-mode simulation (same intrabar convention as Kandle's broker emulator).

    Entries: stop orders fill where the path first reaches them (gap -> open);
    an OCO group's first fill cancels the rest. Exits: stop/target are checked
    along the rest of the path from the fill point, in path order."""
    op, hi, lo, cl = (day[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    t, n, slip = day.index, len(day), cost.slip
    date = t[0].normalize()
    pending = [o for o in orders]
    out, i = [], 0
    while i < n and pending:
        live = [o for o in pending if o.start <= i <= (n - 1 if o.expire is None else o.expire)]
        pending = [o for o in pending if i < (n - 1 if o.expire is None else o.expire) or o.start > i]
        fill = None
        if live:
            path = bar_path(op[i], hi[i], lo[i], cl[i])
            gapped = [o for o in live if (o.entry == "next_open" and o.start == i) or
                      (o.entry == "stop" and (op[i] - o.level) * o.side >= 0)]
            if gapped:
                fill = (gapped[0], op[i], 0, op[i])
            else:
                for k in range(3):
                    hits = [o for o in live if o.entry == "stop" and _cross(path[k], path[k + 1], o.level)]
                    if hits:
                        o = min(hits, key=lambda z: abs(z.level - path[k]))
                        fill = (o, o.level, k, o.level)
                        break
        if fill is None:
            i += 1
            continue
        o, px, k, p_at = fill
        pending = [z for z in pending if z is not o and not (o.oco and z.oco == o.oco)]
        o = _resolve(o, px)
        s, epx = o.side, px + o.side * slip
        last = n - 1 if o.exit_bar is None else min(o.exit_bar, n - 1)
        res = None
        j, seg_start, cur = i, k, p_at
        while res is None and j <= last:
            path = bar_path(op[j], hi[j], lo[j], cl[j])
            if j > i:
                if o.stop is not None and (op[j] - o.stop) * s <= 0:
                    res = (j, op[j] - s * slip, "gap_stop"); break
                if o.target is not None and (op[j] - o.target) * s >= 0:
                    res = (j, op[j], "gap_target"); break
                seg_start, cur = 0, op[j]
            for kk in range(seg_start, 3):
                a, b = (cur if kk == seg_start else path[kk]), path[kk + 1]
                hs = o.stop is not None and _cross(a, b, o.stop)
                ht = o.target is not None and _cross(a, b, o.target)
                if hs and ht:
                    hs, ht = (abs(o.stop - a) <= abs(o.target - a)), (abs(o.stop - a) > abs(o.target - a))
                if hs:
                    res = (j, o.stop - s * slip, "stop"); break
                if ht:
                    res = (j, o.target, "target"); break
            if res is None:
                if j == last:
                    res = (j, cl[j] - s * slip, "time")
                j += 1
        jx, xpx, why = res
        gross = s * (xpx - epx) * o.qty * cost.point_value
        c = cost.round_trip_cost(epx, xpx, o.qty, date)
        out.append(dict(date=date, tag=o.tag, side=s, qty=o.qty, entry_time=t[i], entry=epx,
                        exit_time=t[jx], exit=xpx, reason=why, gross=gross, cost=c, pnl=gross - c))
        i = jx + 1
    return out


def simulate_orders(day: pd.DataFrame, orders: Iterable[Order], cost: CostModel, mode: str = "worst") -> list[dict]:
    """Simulate bracket orders on one session. Positions never overlap.
    mode: "worst" | "best" | "path" (Kandle-compatible intrabar path)."""
    if len(day) == 0:
        return []
    if mode == "path":
        return _simulate_path(day, list(orders), cost)
    op, hi, lo, cl = (day[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    t = day.index
    date = t[0].normalize()
    slip = cost.slip
    fills = []
    for o in orders:
        f = _fill_bar(o, op, hi, lo)
        if f is not None:
            fills.append((f[0], o, f[1]))
    # OCO: earliest fill per group wins; a same-bar tie cancels the group.
    groups: dict[str, list] = {}
    keep = []
    for f in fills:
        (groups.setdefault(f[1].oco, []) if f[1].oco else keep).append(f)
    for g in groups.values():
        first = min(x[0] for x in g)
        winners = [x for x in g if x[0] == first]
        if len(winners) == 1:
            keep.append(winners[0])
    keep.sort(key=lambda x: x[0])
    out, busy_until = [], -1
    for i, o, px in keep:
        if i <= busy_until:
            continue
        o = _resolve(o, px)
        entry_at_open = o.entry == "next_open" or px == op[i]
        epx = px + o.side * slip
        j, xpx, why = _run_bracket(o, i, epx, op, hi, lo, cl, mode, slip, entry_at_open)
        gross = o.side * (xpx - epx) * o.qty * cost.point_value
        c = cost.round_trip_cost(epx, xpx, o.qty, date)
        out.append(dict(date=date, tag=o.tag, side=o.side, qty=o.qty, entry_time=t[i], entry=epx,
                        exit_time=t[j], exit=xpx, reason=why, gross=gross, cost=c, pnl=gross - c))
        busy_until = j
    return out


def simulate_positions(day: pd.DataFrame, target: np.ndarray, cost: CostModel, qty: float = 1.0, tag: str = "") -> list[dict]:
    """Execute a per-bar target position (decided at close i, traded at open i+1)."""
    op, cl = day["open"].to_numpy(float), day["close"].to_numpy(float)
    n = len(op)
    if n < 2:
        return []
    tgt = np.nan_to_num(np.asarray(target, float)[:n]).clip(-1, 1).round()
    tgt[-1] = 0.0  # never carry past the close
    date = day.index[0].normalize()
    slip = cost.slip
    trades, pos, epx, et = [], 0, 0.0, None
    for i in range(n - 1):
        want = int(tgt[i])
        if want == pos:
            continue
        px = op[i + 1]
        if pos != 0:
            xpx = px - pos * slip
            gross = pos * (xpx - epx) * qty * cost.point_value
            c = cost.round_trip_cost(epx, xpx, qty, date)
            trades.append(dict(date=date, tag=tag, side=pos, qty=qty, entry_time=et, entry=epx,
                               exit_time=day.index[i + 1], exit=xpx, reason="signal", gross=gross, cost=c, pnl=gross - c))
        pos = want
        if pos != 0:
            epx, et = px + pos * slip, day.index[i + 1]
    if pos != 0:
        xpx = cl[-1] - pos * slip
        gross = pos * (xpx - epx) * qty * cost.point_value
        c = cost.round_trip_cost(epx, xpx, qty, date)
        trades.append(dict(date=date, tag=tag, side=pos, qty=qty, entry_time=et, entry=epx,
                           exit_time=day.index[-1], exit=xpx, reason="time", gross=gross, cost=c, pnl=gross - c))
    return trades


def to_frame(trades: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(trades, columns=TRADE_COLS)


def daily_pnl(trades: pd.DataFrame, all_days: Iterable[pd.Timestamp] | None = None) -> pd.Series:
    """PnL per session; days without trades count as zero when all_days is given."""
    s = trades.groupby("date")["pnl"].sum() if len(trades) else pd.Series(dtype=float)
    if all_days is not None:
        s = s.reindex(pd.DatetimeIndex(sorted(all_days)), fill_value=0.0)
    return s.astype(float)


def summary(trades: pd.DataFrame, days: Iterable[pd.Timestamp] | None = None) -> dict:
    d = daily_pnl(trades, days)
    m = d.groupby(d.index.to_period("M")).sum() if len(d) else pd.Series(dtype=float)
    eq = d.cumsum()
    dd = float((eq - eq.cummax()).min()) if len(eq) else 0.0
    sd = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
    return dict(
        trades=int(len(trades)), total=float(trades["pnl"].sum()) if len(trades) else 0.0,
        win_rate=float((trades["pnl"] > 0).mean()) if len(trades) else float("nan"),
        avg_trade=float(trades["pnl"].mean()) if len(trades) else float("nan"),
        days=int(len(d)), sharpe_daily=float(d.mean() / sd) if sd and sd > 0 else float("nan"),
        max_drawdown=dd, months=int(len(m)), avg_month=float(m.mean()) if len(m) else float("nan"),
        pct_months_positive=float((m > 0).mean()) if len(m) else float("nan"),
        worst_month=float(m.min()) if len(m) else float("nan"), best_month=float(m.max()) if len(m) else float("nan"),
        costs=float(trades["cost"].sum()) if len(trades) else 0.0,
    )


def run(days: dict[pd.Timestamp, pd.DataFrame], decide: Callable[[pd.Timestamp, pd.DataFrame], list[Order] | np.ndarray | None],
        cost: CostModel, mode: str = "worst", qty: float = 1.0, tag: str = "", gate: Callable | None = None) -> pd.DataFrame:
    """Loop over sessions. `decide` returns orders, a position array, or None.

    `gate(date, proposal) -> proposal | None` is where the independent risk
    controller sits; the engine applies whatever the gate returns.
    """
    out: list[dict] = []
    for d in sorted(days):
        day = days[d]
        prop = decide(d, day)
        if prop is None:
            continue
        if gate is not None:
            prop = gate(d, prop)
            if prop is None:
                continue
        if isinstance(prop, np.ndarray):
            tr = simulate_positions(day, prop, cost, qty=qty, tag=tag)
        else:
            tr = simulate_orders(day, prop, cost, mode=mode)
        if gate is not None and hasattr(gate, "post"):
            tr = gate.post(d, tr, day)
        out.extend(tr)
    return to_frame(out)

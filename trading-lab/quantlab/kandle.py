"""Bridge to Kandle (github.com/Kernel-Hunter/kandle, MIT): an open-source,
browser-based charting app with a Pine-like script language and a headless
backtester. We use it as a SECOND, independently written engine: the same
rule run in Kandle and in quantlab.engine (mode="path") must give the same
trades. Any difference is a bug in one of them.

Times are written as if they were UTC so Kandle's `hour`/`minute` equal the
B3 wall clock of the export.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pandas as pd

KANDLE_DIR = Path(os.environ.get("KANDLE_DIR", "/home/user/ext_repos/Kernel-Hunter__kandle"))

ORB_KSCRIPT = """//@version=5
strategy("ORB parity", overlay = true, initial_capital = 100000000, default_qty_type = strategy.fixed, default_qty_value = 1, commission_value = 0, slippage = {slippage}, process_orders_on_close = true)
offsetMin = input.int({offset_min}, "Range start (min from open)")
rangeMin = input.int({range_min}, "Range length (min)")
barMin = input.int({bar_min}, "Bar length (min)")
buf = input.float({buffer}, "Buffer")
stopMult = input.float({stop_mult}, "Stop x range")
targetR = input.float({target_r}, "Target R (0 = none)")
latestMod = input.int({latest_mod}, "Last entry (minute of day)")
exitMod = input.int({exit_mod}, "Flat (minute of day, 0 = session end)")
minRange = input.float({min_range}, "Min range")

var float openT = na
var float hi = na
var float lo = na
var bool armed = false
var int prevKey = -1
dayKey = year * 10000 + month * 100 + dayofmonth
newDay = dayKey != prevKey
prevKey := dayKey
if newDay
    openT := time
    hi := na
    lo := na
    armed := false
mins = (time - openT) / 60000
mod = hour * 60 + minute
nextMod = mod + barMin
inRange = mins >= offsetMin and mins < offsetMin + rangeMin
if inRange
    hi := na(hi) ? high : math.max(hi, high)
    lo := na(lo) ? low : math.min(lo, low)
lastRangeBar = inRange and mins + barMin >= offsetMin + rangeMin
// computed at top level every bar (no declarations inside the if block)
rangeW = hi - lo
dist = stopMult * rangeW
eL = hi + buf
eS = lo - buf
if lastRangeBar and not na(hi) and rangeW >= minRange and rangeW > 0 and nextMod < latestMod
    strategy.entry("L", strategy.long, stop = eL, oca_name = "orb", oca_type = strategy.oca.cancel)
    strategy.entry("S", strategy.short, stop = eS, oca_name = "orb", oca_type = strategy.oca.cancel)
    if targetR > 0
        strategy.exit("XL", "L", stop = eL - dist, limit = eL + targetR * dist)
        strategy.exit("XS", "S", stop = eS + dist, limit = eS - targetR * dist)
    else
        strategy.exit("XL", "L", stop = eL - dist)
        strategy.exit("XS", "S", stop = eS + dist)
    armed := true
if armed and strategy.position_size == 0 and nextMod >= latestMod
    strategy.cancel("L")
    strategy.cancel("S")
    armed := false
if exitMod > 0 and nextMod >= exitMod and mod < exitMod
    strategy.cancel("L")
    strategy.cancel("S")
    strategy.close_all()
"""


def to_kandle_csv(df: pd.DataFrame, path: Path) -> Path:
    out = pd.DataFrame({"time": df.index.strftime("%Y-%m-%dT%H:%M:00Z"), "open": df["open"], "high": df["high"],
                        "low": df["low"], "close": df["close"], "volume": df["volume"].fillna(0)})
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def orb_script(range_min=30, offset_min=0, bar_min=5, buffer=0.0, stop_mult=1.0, target_r=None,
               latest="14:00", exit_at="16:50", min_range=0.0, slippage=0) -> str:
    hm = lambda s: int(s[:2]) * 60 + int(s[3:5])
    return ORB_KSCRIPT.format(range_min=range_min, offset_min=offset_min, bar_min=bar_min, buffer=buffer,
                              stop_mult=stop_mult, target_r=0 if target_r is None else target_r,
                              latest_mod=hm(latest), exit_mod=hm(exit_at) if exit_at else 0,
                              min_range=min_range, slippage=slippage)


def run_backtest(csv: Path, script: str, out_dir: Path, mintick: float) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = out_dir / "strategy.kscript"
    ks.write_text(script)
    cmd = ["node", "examples/backtest/run.mjs", "--script", str(ks), "--csv", str(csv), "--out", str(out_dir),
           "--mintick", str(mintick)]
    r = subprocess.run(cmd, cwd=KANDLE_DIR, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"kandle failed: {r.stderr[-2000:]}")
    tr = pd.read_csv(out_dir / "trades.csv")
    for c in ("entryTime", "exitTime"):
        tr[c] = pd.to_datetime(tr[c]).dt.tz_localize(None)
    tr["side"] = tr["direction"].map({"long": 1, "short": -1})
    summ = json.loads((out_dir / "summary.json").read_text())
    tr.attrs["total_trades"] = summ.get("totalTrades")
    tr.attrs["net_profit"] = summ.get("summary", {}).get("netProfit")
    return tr


def compare(ours: pd.DataFrame, theirs: pd.DataFrame, tol: float = 1e-6) -> dict:
    """Match trades by entry time; report counts and price mismatches.

    Kandle's runner exports only the LAST 500 trades, so per-trade matching
    covers that window and the whole period is checked through Kandle's
    summary (trade count and net profit, zero-cost runs with qty 1)."""
    totals = {"kandle_total_trades": theirs.attrs.get("total_trades"), "ours_total_trades": int(len(ours)),
              "kandle_net_profit": theirs.attrs.get("net_profit"),
              "ours_net_profit": round(float((ours["side"] * (ours["exit"] - ours["entry"])).sum()), 6)}
    if len(theirs):
        ours = ours[ours["entry_time"] >= theirs["entryTime"].min()]
    a = ours.set_index("entry_time")[["side", "entry", "exit", "exit_time"]]
    b = theirs.set_index("entryTime")[["side", "entryPrice", "exitPrice", "exitTime"]].rename(columns={"side": "k_side"})
    both = a.join(b, how="inner")
    bad = both[(both["side"] != both["k_side"]) | ((both["entry"] - both["entryPrice"]).abs() > tol)
               | ((both["exit"] - both["exitPrice"]).abs() > tol) | (both["exit_time"] != both["exitTime"])]
    return {**totals, "ours": len(a), "kandle": len(b), "matched": len(both), "mismatched": len(bad),
            "only_ours": [str(x) for x in a.index.difference(b.index)[:10]],
            "only_kandle": [str(x) for x in b.index.difference(a.index)[:10]],
            "examples": json.loads(bad.head(5).to_json(orient="index", date_format="iso", default_handler=str))}

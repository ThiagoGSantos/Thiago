"""Two independent engines (quantlab path mode vs Kandle's broker emulator)
must produce identical ORB trades on the same bars. Synthetic bars here only
exercise the mechanics."""
import shutil

import numpy as np
import pandas as pd
import pytest

from quantlab import data, engine, kandle, strategies
from quantlab.costs import CostModel

pytestmark = pytest.mark.skipif(shutil.which("node") is None or not (kandle.KANDLE_DIR / "node_modules").exists(),
                                reason="Kandle not installed")


def synthetic(days=30, seed=1):
    rng = np.random.default_rng(seed)
    frames, px = [], 40.0
    for d in pd.bdate_range("2025-03-03", periods=days):
        idx = pd.date_range(d + pd.Timedelta("10:00:00"), d + pd.Timedelta("16:55:00"), freq="5min")
        c = px + np.cumsum(rng.normal(0, 0.06, len(idx)))
        c = np.round(c, 2)
        o = np.r_[px, c[:-1]] + np.round(rng.normal(0, 0.01, len(idx)), 2)
        h = np.round(np.maximum(o, c) + np.abs(rng.normal(0, 0.04, len(idx))), 2)
        l = np.round(np.minimum(o, c) - np.abs(rng.normal(0, 0.04, len(idx))), 2)
        frames.append(pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 100.0}, index=idx))
        px = c[-1]
    return pd.concat(frames)


@pytest.mark.parametrize("target_r", [None, 1.5])
def test_orb_parity(tmp_path, target_r):
    df = synthetic()
    cost = CostModel("X", 1.0, 0.01, 0, 0, 0, 0, 0)
    strat = strategies.ORB(range_min=30, offset_min=5, buffer=0.01, stop_mult=1.0, target_r=target_r,
                           latest="14:00", exit_at="16:50", min_range=0.05)
    ours = engine.run(data.to_days(df), strat, cost, mode="path")
    csv = kandle.to_kandle_csv(df, tmp_path / "bars.csv")
    script = kandle.orb_script(30, 5, 5, 0.01, 1.0, target_r, "14:00", "16:50", 0.05)
    theirs = kandle.run_backtest(csv, script, tmp_path / "out", mintick=0.01)
    rep = kandle.compare(ours, theirs, tol=1e-6)
    assert rep["ours"] > 10
    assert rep["mismatched"] == 0 and rep["ours"] == rep["kandle"] == rep["matched"], rep

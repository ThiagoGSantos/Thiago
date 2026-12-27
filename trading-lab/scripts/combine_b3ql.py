"""Combine the published out-of-sample daily PnL of b3-quant-lab's WIN strategies.

    python scripts/combine_b3ql.py <b3-quant-lab/reports>

Real B3 data, 1 contract per strategy, costs included by that lab. It answers
one question: does mixing strategies reach R$ 250/day, and at what size?
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantlab import costs, validate  # noqa: E402

GOAL_DAY = 250.0


def load(reports: Path) -> tuple[pd.DataFrame, dict]:
    pnl, info = {}, {}
    for f in sorted(reports.glob("*_WIN_N_M5/report.json")):
        r = json.loads(f.read_text())
        cum = pd.Series(r["equity"]["pnl"], index=pd.to_datetime(r["equity"]["dates"]))
        pnl[r["strategy"]] = cum.diff().fillna(cum.iloc[0])  # the report stores the running total
        info[r["strategy"]] = {"verdict": r["verdict"], "trials": r["trials_on_dataset"], "reported_total": r["oos"]["total_pnl"]}
    return pd.DataFrame(pnl), info


def stats(x: pd.Series, trials: int) -> dict:
    eq = np.r_[0.0, x.cumsum()]
    dd = float((eq - np.maximum.accumulate(eq)).min())
    k = GOAL_DAY / x.mean() if x.mean() > 0 else float("nan")
    m = x.groupby(x.index.to_period("M")).sum()
    # shortcut: variance of trial Sharpes set to 1/T (pure noise); use the real trial matrix once it exists
    return {"R$/dia": x.mean(), "R$/mes": m.mean(), "meses+": (m > 0).mean(), "sharpe_ano": validate.sharpe(x) * 252**0.5,
            "DD": dd, "DSR": validate.dsr(x.to_numpy(), trials, 1 / len(x)), "x p/ 250/dia": k, "DD nesse tamanho": dd * k,
            "pior mes nesse tam.": m.min() * k, "R$/mes liq. IR": costs.monthly_after_tax(m * k).mean()}


if __name__ == "__main__":
    P, info = load(Path(sys.argv[1]))
    for s, i in info.items():
        assert abs(P[s].sum() - i["reported_total"]) < 1, f"{s}: series does not match its own report"
    good = [s for s, i in info.items() if i["verdict"] == "PROMISING"]
    common = P.dropna()
    trials = max(i["trials"] for i in info.values())
    print(json.dumps(info, indent=0), f"\ndias em comum: {len(common)} ({common.index[0].date()} a {common.index[-1].date()}), tentativas: {trials}")
    rows = {s: common[s] for s in common} | {"MISTURA promissoras": common[good].sum(axis=1), "MISTURA todas": common.sum(axis=1)}
    pd.set_option("display.width", 250)
    print(pd.DataFrame({k: stats(v, trials) for k, v in rows.items()}).T.round(2).to_string())
    print("\ncorrelacao\n", common[good].corr().round(2).to_string())
    print("\npor ano (1 contrato cada)\n", common[good].assign(MISTURA=common[good].sum(axis=1)).groupby(common.index.year).sum().round(0).to_string())

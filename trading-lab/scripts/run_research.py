"""End-to-end WIN/PETR4 research run (paper only).

    python scripts/run_research.py --data data/Precos_WIN_PETR4 --out results

Steps (each writes JSON under results/<SYMBOL>/ and can be re-run):
 1. load + quality-check every CSV, pick the 5-minute series per symbol
 2. reproduce the rules registered earlier (PETR4 0,52; 30-min breakout)
 3. run the strategy zoo (ORB, noise-area, UT Bot, VWAP reversion) -> daily PnL matrix
 4. walk-forward: pick the best variant on past years only, trade the next year
 5. charge for the search: DSR (n variants), PBO (CSCV), RAS bounds, random-direction p
 6. time-of-day and regime breakdowns (HMM fitted on past data only)
 7. probabilistic forecast (quantile GBM + adaptive conformal) and symbolic regression
 8. adaptive fixed-share Hedge over the top training variants (state saved)
 9. independent risk controller on the final book; R$ 5,000/month goal analysis
Nothing here can send an order. Results are only as good as the export they read.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantlab import adaptive, costs, data, engine, forecast, kandle, regimes, risk, strategies, symreg, validate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/home/user/trabalho")  # replaced by --work in main()
GOAL_MONTH = 5000.0
QTY = {"WIN": 1, "PETR4": 2500}
TICK = {"WIN": 5.0, "PETR4": 0.01}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def jdump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# ----------------------------------------------------------------------------- 1. data
def discover(data_dir: Path) -> dict:
    found: dict[str, list] = {}
    for f in sorted(data_dir.rglob("*.csv")):
        name = f.name.upper()
        sym = "WIN" if "WIN" in name else ("PETR4" if "PETR" in name else None)
        if sym is None:
            continue
        try:
            df = data.read_bars(f)
        except Exception as e:  # noqa: BLE001 - report and continue
            log(f"skip {f.name}: {e}")
            continue
        mins = data.bar_minutes(df) if len(df) > 10 else float("nan")
        found.setdefault(sym, []).append({"file": str(f), "rows": len(df), "minutes": mins,
                                          "first": str(df.index.min()), "last": str(df.index.max())})
    return found


def load_primary(found: dict, sym: str, target_min: float = 5.0) -> tuple[pd.DataFrame, dict]:
    cands = [x for x in found.get(sym, []) if abs(x["minutes"] - target_min) < 0.5]
    if not cands:
        cands = sorted([x for x in found.get(sym, []) if x["minutes"] == x["minutes"] and x["minutes"] < 1440],
                       key=lambda x: (abs(x["minutes"] - target_min), -x["rows"]))
    if not cands:
        raise SystemExit(f"no intraday file for {sym}")
    best = max(cands, key=lambda x: x["rows"]) if abs(cands[0]["minutes"] - target_min) < 0.5 else cands[0]
    df, rep = data.clean_bars(data.read_bars(best["file"]))
    return df, {"file": best["file"], **rep.as_dict()}


# ----------------------------------------------------------------------------- 2. pre-registered rules
def prior_rules(sym: str, days: dict) -> dict:
    """Rules fixed BEFORE this run, evaluated as written: no tuning at all."""
    rules = {}
    if sym == "WIN":
        rules["b3ql_006_retest_s025"] = lambda: strategies.OpeningRetest(days, s=0.25, qty=1, name="retest")
    if sym == "PETR4":
        rules["petr4_052_rule"] = lambda: strategies.FixedOffset(0.52, 0.25, 0.14, qty=2500, name="r052")
        rules["petr4_30min_breakout"] = lambda: strategies.ORB(range_min=30, offset_min=5, buffer=0.01, stop_mult=1.0,
                                                               target_r=None, latest="14:00", min_range=0.05, qty=2500, name="brk30")
    out = {}
    for name, mk in rules.items():
        res = {}
        for mode in ("worst", "path", "best"):
            for slip in (0.0, 1.0):
                cost = costs.default_costs(sym, slippage_ticks=slip)
                tr = engine.run(days, mk(), cost, mode=mode)
                yr = tr.groupby(tr["date"].dt.year)["pnl"].agg(["count", "sum"]) if len(tr) else pd.DataFrame()
                res[f"{mode}_slip{int(slip)}"] = {"total": float(tr["pnl"].sum()) if len(tr) else 0.0, "trades": int(len(tr)),
                                                  "by_year": {int(k): {"trades": int(r["count"]), "pnl": round(float(r["sum"]), 2)} for k, r in yr.iterrows()}}
        out[name] = res
    return out


# ----------------------------------------------------------------------------- 2b. two-engine parity on the real bars
def kandle_parity(sym: str, df: pd.DataFrame, out: Path) -> dict:
    """Same ORB in quantlab (path mode) and in Kandle, zero costs: trades must match one for one."""
    if not (kandle.KANDLE_DIR / "node_modules").exists():
        return {"skipped": "Kandle not installed"}
    days = data.to_days(df)
    last_bar = min(g.index[-1] for g in days.values()).strftime("%H:%M")
    bar_min = int(round(data.bar_minutes(df)))
    cfg = dict(range_min=30, offset_min=bar_min, buffer=TICK[sym], stop_mult=1.0, target_r=1.5, latest="14:00", exit_at=last_bar)
    cost0 = costs.default_costs(sym, slippage_ticks=0)
    ours = engine.run(days, strategies.ORB(**cfg), cost0, mode="path")
    csv = kandle.to_kandle_csv(df, WORK / sym / "kandle_bars.csv")
    script = kandle.orb_script(cfg["range_min"], cfg["offset_min"], bar_min, cfg["buffer"], cfg["stop_mult"], cfg["target_r"],
                               cfg["latest"], cfg["exit_at"], 0.0)
    theirs = kandle.run_backtest(csv, script, WORK / sym / "kandle_out", mintick=TICK[sym])
    rep = kandle.compare(ours, theirs, tol=TICK[sym] / 10)
    rep["config"] = cfg
    return rep


# ----------------------------------------------------------------------------- 3. zoo
def variant_grid(sym: str) -> list[dict]:
    t = TICK[sym]
    out = []
    for rm, off, sm, tr, lt in itertools.product([5, 10, 15, 30, 60], [0, 5], [0.5, 1.0], [None, 1.0, 2.0], ["12:00", "14:00"]):
        out.append({"family": "orb", "range_min": rm, "offset_min": off, "buffer": t, "stop_mult": sm, "target_r": tr, "latest": lt})
    for mult, chk, vw in itertools.product([0.8, 1.0, 1.2, 1.5], [15, 30, 60], [True, False]):
        out.append({"family": "noise", "mult": mult, "check_min": chk, "use_vwap": vw})
    for key, n, tf in itertools.product([1.0, 2.0, 3.0], [10, 14], [5, 15]):
        out.append({"family": "utbot", "key": key, "atr_n": n, "tf": tf})
    for k, st in itertools.product([1.5, 2.0, 3.0], [30, 60]):
        out.append({"family": "vwap_rev", "k": k, "start_min": st})
    if sym == "PETR4":
        out.append({"family": "fixed_offset", "offset": 0.52, "stop": 0.25, "target": 0.14})
    if sym == "WIN":
        for sm in (0.2, 0.25, 0.3):
            out.append({"family": "retest", "s": sm})
    for i, v in enumerate(out):
        v["id"] = f"{v['family']}_{i:03d}"
    return out


_G: dict = {}


def _init(sym, df, slip_ticks, fee):
    _G["sym"], _G["df"] = sym, df
    _G["days"] = data.to_days(df)
    _G["cost"] = costs.default_costs(sym, slippage_ticks=slip_ticks, fee_per_unit_side=fee) if sym == "WIN" else \
        costs.default_costs(sym, slippage_ticks=slip_ticks)
    _G["d15"] = data.to_days(data.resample(df, "15min"))


def _run_variant(v: dict) -> tuple[str, pd.DataFrame]:
    sym, days, cost = _G["sym"], _G["days"], _G["cost"]
    q = QTY[sym]
    f = v["family"]
    if f == "orb":
        s = strategies.ORB(range_min=v["range_min"], offset_min=v["offset_min"], buffer=v["buffer"], stop_mult=v["stop_mult"],
                           target_r=v["target_r"], latest=v["latest"], qty=q, name=v["id"])
        tr = engine.run(days, s, cost, mode="worst")
    elif f == "fixed_offset":
        s = strategies.FixedOffset(v["offset"], v["stop"], v["target"], qty=q, name=v["id"])
        tr = engine.run(days, s, cost, mode="worst")
    elif f == "retest":
        s = strategies.OpeningRetest(days, s=v["s"], qty=q, name=v["id"])
        tr = engine.run(days, s, cost, mode="worst")
    elif f == "noise":
        s = strategies.NoiseArea(days, mult=v["mult"], check_min=v["check_min"], use_vwap=v["use_vwap"], name=v["id"])
        tr = engine.run(days, s, cost, qty=q, tag=v["id"])
    elif f == "utbot":
        dd = days if v["tf"] == 5 else _G["d15"]
        bars = pd.concat([dd[k] for k in sorted(dd)])
        s = strategies.UTBot(bars, key=v["key"], atr_n=v["atr_n"], name=v["id"])
        tr = engine.run(dd, s, cost, qty=q, tag=v["id"])
    elif f == "vwap_rev":
        s = strategies.VWAPRevert(k=v["k"], start_min=v["start_min"], name=v["id"])
        tr = engine.run(days, s, cost, qty=q, tag=v["id"])
    else:
        raise ValueError(f)
    return v["id"], tr


def run_zoo(sym: str, df: pd.DataFrame, slip_ticks: float = 1.0, fee: float = 0.30, workers: int = 4):
    grid = variant_grid(sym)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(sym, df, slip_ticks, fee)) as ex:
        res = dict(ex.map(_run_variant, grid, chunksize=4))
    all_days = sorted(data.to_days(df))
    M = pd.DataFrame({k: engine.daily_pnl(t, all_days) for k, t in res.items()})
    return grid, res, M


# ----------------------------------------------------------------------------- 4-5. walk-forward + stats
def walk_forward_pick(M: pd.DataFrame, trades: dict, min_trades: int = 60) -> tuple[pd.Series, list[dict]]:
    oos, picks = [], []
    for tr_d, te_d in validate.walk_forward_splits(M.index, test="Y", min_train_days=250):
        Mt = M.loc[tr_d]
        n_tr = {k: int(((trades[k]["date"] >= tr_d.min()) & (trades[k]["date"] <= tr_d.max())).sum()) for k in M.columns}
        ok = [k for k in M.columns if n_tr[k] >= min_trades]
        if not ok:
            continue
        sh = (Mt[ok].mean() / Mt[ok].std(ddof=1)).replace([np.inf, -np.inf], np.nan).dropna()
        best = sh.idxmax()
        oos.append(M.loc[te_d, best])
        picks.append({"test_year": str(te_d[0].year), "pick": best, "train_sharpe_daily": float(sh[best]),
                      "test_total": float(M.loc[te_d, best].sum()), "test_days": len(te_d)})
    return (pd.concat(oos) if oos else pd.Series(dtype=float)), picks


def search_stats(M: pd.DataFrame, oos: pd.Series) -> dict:
    sr = (M.mean() / M.std(ddof=1)).replace([np.inf, -np.inf], np.nan).dropna()
    out = {"n_variants": int(M.shape[1]), "best_in_sample": sr.idxmax(), "best_in_sample_sharpe_daily": float(sr.max())}
    if len(oos) > 30:
        out["oos_psr"] = validate.psr(oos.to_numpy())
        out["oos_dsr"] = validate.dsr(oos.to_numpy(), n_trials=M.shape[1], var_trials=float(sr.var()))
    try:
        cols = [c for c in M.columns if M[c].std() > 0]
        out["pbo"] = validate.pbo_cscv(M[cols].to_numpy(), n_blocks=10)
        lb = validate.ras_sharpe_lower_bounds(M[cols].to_numpy())
        out["ras_best_lower_bound_daily"] = float(lb.max())
        out["ras_n_positive"] = int((lb > 0).sum())
    except Exception as e:  # noqa: BLE001
        out["stats_error"] = str(e)
    return out


def money(daily: pd.Series) -> dict:
    if len(daily) == 0:
        return {}
    m = daily.groupby(daily.index.to_period("M")).sum()
    eq = daily.cumsum()
    return {"days": int(len(daily)), "total": float(daily.sum()), "avg_day": float(daily.mean()),
            "avg_month": float(m.mean()), "median_month": float(m.median()), "pct_months_positive": float((m > 0).mean()),
            "worst_month": float(m.min()), "best_month": float(m.max()), "max_drawdown": float((eq - eq.cummax()).min()),
            "avg_month_after_tax": float(costs.monthly_after_tax(m).mean()),
            "months": {str(k): round(float(v), 2) for k, v in m.items()}}


# ----------------------------------------------------------------------------- 6. breakdowns
def by_hour(trades: pd.DataFrame) -> dict:
    if len(trades) == 0:
        return {}
    h = pd.to_datetime(trades["entry_time"]).dt.strftime("%H")
    g = trades.groupby(h)["pnl"].agg(["count", "sum", "mean"])
    return {k: {"trades": int(r["count"]), "total": float(r["sum"]), "avg": float(r["mean"])} for k, r in g.iterrows()}


def regime_breakdown(days: dict, oos: pd.Series) -> dict:
    feat = regimes.daily_features(days)
    probs = regimes.walk_forward_regimes(feat, k=2, train_days=500, refit_every=21)
    j = pd.DataFrame({"pnl": oos}).join(probs, how="inner")
    if len(j) < 30:
        return {}
    calm = j["p0"] > 0.5
    return {"days_calm": int(calm.sum()), "days_volatile": int((~calm).sum()),
            "avg_pnl_calm": float(j.loc[calm, "pnl"].mean()), "avg_pnl_volatile": float(j.loc[~calm, "pnl"].mean()),
            "note": "regime probabilities use data up to the previous session only"}


# ----------------------------------------------------------------------------- 7. forecast + symbolic
def _cost_arrays(j: pd.DataFrame, cost: costs.CostModel, qty: float) -> np.ndarray:
    """Round-trip cost in R$ per trade (slippage both sides + fees) for each row."""
    return np.array([2 * cost.slip * qty * cost.point_value + cost.round_trip_cost(e, x, qty, d)
                     for e, x, d in zip(j["entry"], j["exit"], j.index)])


def forecast_book(sym: str, days: dict, cost: costs.CostModel, qty: float) -> dict:
    df = forecast.session_features(days, decision_min=30).dropna(subset=forecast.FEATURES[:4])
    wf = forecast.walk_forward_quantile(df.fillna(0), forecast.FEATURES, min_train=250)
    if len(wf) == 0:
        return {}
    j = df.join(wf, how="inner")
    c_rs = _cost_arrays(j, cost, qty)
    thr = c_rs / (j["entry"].to_numpy() * qty * cost.point_value)      # cost as a log-return hurdle
    move = (j["exit"] - j["entry"]).to_numpy() * qty * cost.point_value

    def book(sd):
        return pd.Series(sd * move - np.abs(sd) * c_rs, index=j.index)

    side_int = np.where(j["lo"] > thr, 1, np.where(j["hi"] < -thr, -1, 0))
    side_med = np.where(j["pred"] > thr, 1, np.where(j["pred"] < -thr, -1, 0))
    return {"days": int(len(j)), "direction_hit_rate": float((np.sign(j["pred"]) == np.sign(j["label"])).mean()),
            "interval_coverage": float(((j["label"] >= j["lo"]) & (j["label"] <= j["hi"])).mean()),
            "interval_rule": money(book(side_int)), "median_rule": money(book(side_med)),
            "trades_interval_rule": int(np.abs(side_int).sum()), "trades_median_rule": int(np.abs(side_med).sum())}


def symbolic_book(days: dict, cost: costs.CostModel, qty: float, seed: int = 0) -> dict:
    df = forecast.session_features(days, decision_min=30).dropna(subset=forecast.FEATURES[:4]).fillna(0)
    years = sorted(set(df.index.year))
    rows, formulas = [], []
    for y in years:
        tr, te = df[df.index.year < y], df[df.index.year == y]
        if len(tr) < 250 or len(te) == 0:
            continue
        mu, sd = tr[forecast.FEATURES].mean(), tr[forecast.FEATURES].std() + 1e-12
        res = symreg.evolve(((tr[forecast.FEATURES] - mu) / sd).to_numpy(), tr["label"].to_numpy(), forecast.FEATURES,
                            pop=300, gens=30, seed=seed)
        f_tr = res["tree"].eval(((tr[forecast.FEATURES] - mu) / sd).to_numpy())
        thr = float(np.quantile(np.abs(f_tr), 0.7))           # trade the top 30% strongest signals, set on training
        f_te = res["tree"].eval(((te[forecast.FEATURES] - mu) / sd).to_numpy())
        sd_te = np.where(np.abs(f_te) > thr, np.sign(f_te), 0)
        gross = sd_te * (te["exit"] - te["entry"]).to_numpy() * qty * cost.point_value
        rows.append(pd.Series(gross - np.abs(sd_te) * _cost_arrays(te, cost, qty), index=te.index))
        formulas.append({"test_year": y, "formula": res["formula"], "train_fitness": res["fitness"]})
    return {"oos": money(pd.concat(rows)) if rows else {}, "formulas": formulas}


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="ORIGINAL export folder; opened read-only, never written")
    ap.add_argument("--work", type=Path, default=Path("/home/user/trabalho"), help="separate folder for working copies and caches")
    ap.add_argument("--out", default=ROOT / "results", type=Path)
    ap.add_argument("--symbols", nargs="+", default=["WIN", "PETR4"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints",
                    help="where adaptive state is saved; point it elsewhere for test runs")
    a = ap.parse_args()
    risk.assert_paper_only()
    src = a.data.resolve()
    for target in (a.out.resolve(), a.work.resolve(), a.checkpoints.resolve()):
        if target == src or src in target.parents:
            raise SystemExit(f"refusing to write inside the original export: {target}")
    a.work.mkdir(parents=True, exist_ok=True)
    global WORK
    WORK = a.work
    manifest = data.file_manifest(src)
    found = discover(src)
    jdump({"export_folder": str(src), "sha256": manifest, "files": found}, a.out / "data_inventory.json")
    for sym in a.symbols:
        if sym not in found:
            log(f"{sym}: no files"); continue
        out = a.out / sym
        df, qrep = load_primary(found, sym)
        jdump(qrep, out / "data_quality.json")
        log(f"{sym}: {qrep['rows']} bars, {qrep['days']} days, {qrep['first']} -> {qrep['last']}, jumps flagged {len(qrep['big_jumps'])}")
        days = data.to_days(df)
        cost = costs.default_costs(sym)
        jdump(prior_rules(sym, days), out / "prior_rules.json")
        log(f"{sym}: pre-registered rules done")
        try:
            par = kandle_parity(sym, df, out)
        except Exception as e:  # noqa: BLE001 - record, never hide
            par = {"error": str(e)[-500:]}
        jdump(par, out / "kandle_parity.json")
        log(f"{sym}: kandle parity {par.get('matched')}/{par.get('ours')} matched, {par.get('mismatched')} mismatched")
        # 3. zoo, three cost scenarios for WIN fee sensitivity
        grid, trades, M = run_zoo(sym, df, workers=a.workers)
        raw = a.work / sym; raw.mkdir(parents=True, exist_ok=True)
        M.to_csv(raw / "daily_pnl_matrix.csv")
        summ = {v["id"]: {**{k: v[k] for k in v if k != "id"}, **engine.summary(trades[v["id"]], M.index)} for v in grid}
        jdump(summ, out / "zoo_summary.json")
        log(f"{sym}: zoo done, {len(grid)} variants")
        # 4-5. walk-forward + search statistics
        oos, picks = walk_forward_pick(M, trades)
        jdump({"picks": picks, "oos": money(oos), "search": search_stats(M, oos)}, out / "walk_forward.json")
        # random-direction test on the OOS trades actually taken
        oos_tr = pd.concat([trades[p["pick"]][trades[p["pick"]]["date"].dt.year == int(p["test_year"])] for p in picks]) if picks else pd.DataFrame()
        rdp = validate.random_direction_pvalue(oos_tr["gross"].to_numpy(), oos_tr["cost"].to_numpy()) if len(oos_tr) > 20 else None
        # 6. breakdowns
        jdump({"by_hour_oos": by_hour(oos_tr), "regime_oos": regime_breakdown(days, oos), "random_direction_p": rdp},
              out / "breakdowns.json")
        # 7. forecast + symbolic regression
        jdump(forecast_book(sym, days, cost, QTY[sym]), out / "forecast.json")
        jdump(symbolic_book(days, cost, QTY[sym]), out / "symbolic.json")
        log(f"{sym}: forecast + symbolic done")
        # 8. adaptive Hedge over the top-10 variants of the first training window, replayed forward
        if picks:
            first_test = pd.Timestamp(f"{picks[0]['test_year']}-01-01")
            tr = M[M.index < first_test]
            top = (tr.mean() / tr.std(ddof=1)).replace([np.inf, -np.inf], np.nan).dropna().nlargest(10).index.tolist()
            st = adaptive.HedgeState(top, eta=0.5, share=0.02, scale=float(tr[top].abs().mean().mean() or 1.0))
            adaptive.follow_the_leader_replay(tr[top], st)      # warm up on training days
            book = adaptive.follow_the_leader_replay(M.loc[M.index >= first_test, top], st)
            st.save(a.checkpoints / f"hedge_{sym}.json")
            jdump({"experts": top, "oos": money(book), "final_weights": dict(zip(st.experts, st.weights))}, out / "adaptive.json")
        # 9. independent risk controller on the walk-forward book + goal
        rc = risk.RiskController(ROOT / "config" / "risk.toml", sym, audit_path=out / "risk_audit.jsonl")
        kept = []
        for d in sorted(oos_tr["date"].unique()) if len(oos_tr) else []:
            day_tr = oos_tr[oos_tr["date"] == d].to_dict("records")
            if rc(d, np.zeros(1)) is None:
                continue
            kept.extend(rc.post(d, day_tr))
        gated = engine.daily_pnl(engine.to_frame(kept), oos.index) if kept else pd.Series(dtype=float)
        avg_m = money(gated).get("avg_month", 0.0) if len(gated) else 0.0
        units = GOAL_MONTH / avg_m if avg_m and avg_m > 0 else None
        jdump({"risk_gated_oos": money(gated), "units_for_goal": units,
               "bootstrap_goal_at_1x": validate.block_bootstrap_months(gated, GOAL_MONTH) if len(gated) > 40 else {},
               "note": "units_for_goal scales a 1-unit book linearly; risk limits and liquidity must be re-checked at that size"},
              out / "goal.json")
        log(f"{sym}: done")
    data.assert_untouched(src, manifest)
    log("original export verified unchanged (SHA-256 of every file)")


if __name__ == "__main__":
    main()

"""Tests for data loading, costs, engine and the risk controller.
Synthetic bars are used ONLY to check mechanics, never as research results."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab import data, engine, risk, strategies
from quantlab.costs import CostModel, monthly_after_tax

ROOT = Path(__file__).resolve().parents[1]


def cm(slip=0.0, fee=0.0, rate=0.0):
    return CostModel("X", point_value=1.0, tick=1.0, slippage_ticks=slip, fee_per_unit_side=fee,
                     fee_rate_side=rate, fee_rate_side_after=rate, brokerage_per_order=0.0)


def bars(rows, start="2025-03-10 10:00", freq="5min"):
    idx = pd.date_range(start, periods=len(rows), freq=freq)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=100.0)


def test_read_bars_decimal_comma(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("Data;Hora;Abertura;Máxima;Mínima;Fechamento;Volume\n"
                 "10/03/2025;10:00:00;120.345,00;120.400,00;120.300,00;120.350,00;1.000\n"
                 "10/03/2025;10:05:00;120.350,00;120.500,00;120.340,00;120.480,00;2.000\n", encoding="utf-8")
    df = data.read_bars(p)
    assert df["open"].iloc[0] == 120345.0
    assert df["close"].iloc[1] == 120480.0
    assert df.index[1] == pd.Timestamp("2025-03-10 10:05")


def test_read_bars_dot_decimal(tmp_path):
    p = tmp_path / "y.csv"
    p.write_text("date;open;high;low;close;volume\n2025-03-10 10:00;41.34;41.40;41.30;41.35;100\n")
    df = data.read_bars(p)
    assert df["close"].iloc[0] == 41.35


def test_clean_flags_jump_and_fixes_ohlc():
    rng = np.random.default_rng(0)
    c = 40 + np.cumsum(rng.normal(0, 0.01, 200))
    df = bars(np.c_[c, c + 0.02, c - 0.02, c])
    df.iloc[100, :4] = [c[99], c[99] * 1.06, c[99], c[99] * 1.06]   # 6% jump
    df.iloc[10, 1] = df.iloc[10, 3] - 0.5                               # high below close
    out, rep = data.clean_bars(df)
    assert rep.bad_ohlc == 1 and rep.big_jumps == ["2025-03-10"]
    assert (out["high"] >= out[["open", "close"]].max(axis=1)).all()


def test_stop_entry_worst_vs_best_same_bar():
    day = bars([[100, 101, 99, 100], [100, 103, 97, 100], [100, 100, 100, 100]])
    o = engine.Order(+1, "stop", 102, 1, None, stop=98, target=103)
    w = engine.simulate_orders(day, [o], cm(), mode="worst")[0]
    b = engine.simulate_orders(day, [o], cm(), mode="best")[0]
    assert w["reason"] == "stop" and w["pnl"] == -4
    assert b["reason"] == "target" and b["pnl"] == 1


def test_gap_through_stop_fills_at_open_with_slippage():
    day = bars([[100, 100, 100, 100], [100, 101, 99.5, 100.5], [95, 96, 94, 95]])
    o = engine.Order(+1, "next_open", start=1, stop=99, target=None)
    t = engine.simulate_orders(day, [o], cm(slip=0.5))[0]
    assert t["reason"] == "gap_stop" and t["entry"] == 100.5 and t["exit"] == 94.5


def test_oco_same_bar_tie_is_skipped():
    day = bars([[100, 100, 100, 100], [100, 105, 95, 100], [100, 100, 100, 100]])
    a = engine.Order(+1, "stop", 102, 1, oco="g", stop=99)
    b = engine.Order(-1, "stop", 98, 1, oco="g", stop=101)
    assert engine.simulate_orders(day, [a, b], cm()) == []


def test_positions_execute_next_open_and_flat_at_close():
    day = bars([[10, 10, 10, 10], [11, 11, 11, 11], [12, 12, 12, 12], [13, 13, 13, 13]])
    tr = engine.simulate_positions(day, np.array([1, 1, 1, 1]), cm(fee=0.1))
    assert len(tr) == 1 and tr[0]["entry"] == 11 and tr[0]["exit"] == 13
    assert tr[0]["pnl"] == pytest.approx(2 - 0.2)


def test_costs_fee_change_date():
    c = CostModel("PETR4", 1.0, 0.01, 0, 0, 0.00023, 0.000234, 0)
    before = c.round_trip_cost(40, 40, 1000, pd.Timestamp("2026-12-30"))
    after = c.round_trip_cost(40, 40, 1000, pd.Timestamp("2027-01-04"))
    assert before == pytest.approx(80000 * 0.00023) and after == pytest.approx(80000 * 0.000234)


def test_monthly_tax_carry_forward():
    s = pd.Series([1000.0, -400.0, 1000.0])
    out = monthly_after_tax(s)
    assert list(out.round(2)) == [800.0, -400.0, 880.0]


def test_orb_long_trade():
    rows = [[100, 101, 99, 100]] * 6 + [[100, 102, 100, 101.5], [101.5, 104, 101, 104], [104, 104, 104, 104]]
    day = bars(rows)
    orders = strategies.ORB(range_min=30, latest="23:00")(day.index[0], day)
    tr = engine.simulate_orders(day, orders, cm())
    assert len(tr) == 1 and tr[0]["side"] == 1 and tr[0]["entry"] == 101 and tr[0]["exit"] == 104


def test_risk_controller_limits(tmp_path):
    cfg = tmp_path / "risk.toml"
    cfg.write_text('[global]\nmode="paper"\n[X]\nmax_qty=2\nmax_orders_per_day=1\ndaily_loss_limit=5\n'
                   'monthly_loss_limit=100\nmax_drawdown=8\nlatest_entry="23:00"\nblocked_dates=["2025-03-11"]\n')
    rc = risk.RiskController(cfg, "X", audit_path=tmp_path / "audit.jsonl")
    o = engine.Order(+1, "stop", 1, qty=5)
    kept = rc(pd.Timestamp("2025-03-10"), [o, engine.Order(-1, "stop", 1)])
    assert len(kept) == 1 and kept[0].qty == 2
    assert rc(pd.Timestamp("2025-03-11"), [o]) is None
    t = lambda h, p: dict(entry_time=pd.Timestamp(f"2025-03-10 {h}"), pnl=p)
    kept = rc.post(pd.Timestamp("2025-03-10"), [t("10:00", -6), t("11:00", 3)])
    assert len(kept) == 1                      # second trade dropped after the daily limit
    rc.post(pd.Timestamp("2025-03-12"), [t("10:00", -3)])
    assert rc.state["killed"] is True          # drawdown 9 >= 8
    assert rc(pd.Timestamp("2025-03-13"), [o]) is None
    assert (tmp_path / "audit.jsonl").read_text().count("kill") >= 1


def test_paper_only_guard(monkeypatch, tmp_path):
    monkeypatch.setenv("QUANTLAB_LIVE", "1")
    with pytest.raises(RuntimeError):
        risk.assert_paper_only()
    monkeypatch.delenv("QUANTLAB_LIVE")
    cfg = tmp_path / "r.toml"
    cfg.write_text('[global]\nmode="live"\n[X]\n')
    with pytest.raises(RuntimeError):
        risk.RiskController(cfg, "X")


def test_repo_risk_config_is_paper():
    rc = risk.RiskController(ROOT / "config" / "risk.toml", "WIN")
    assert rc.cfg["max_qty"] > 0


def test_bar_path_nearer_extreme_first():
    assert engine.bar_path(100, 101, 95, 98) == [100, 101, 95, 98]   # high nearer
    assert engine.bar_path(100, 106, 99, 98) == [100, 99, 106, 98]   # low nearer
    assert engine.bar_path(100, 102, 98, 100) == [100, 102, 98, 100]  # tie -> high first


def test_path_mode_entry_then_stop_in_same_bar():
    # bar 1 path: 100 -> 103 (fills long stop at 102) -> 97 (hits stop 99) -> 100
    day = bars([[100, 100, 100, 100], [100, 103, 97, 100], [100, 100, 100, 100]])
    o = engine.Order(+1, "stop", 102, 1, None, stop=99, target=110)
    t = engine.simulate_orders(day, [o], cm(), mode="path")[0]
    assert t["reason"] == "stop" and t["entry"] == 102 and t["exit"] == 99


def test_path_mode_oco_first_on_path_wins():
    # bar 1 path: 100 -> 98 (low nearer: short stop 98.5 fills) -> 103 -> 101
    day = bars([[100, 100, 100, 100], [100, 103, 98, 101], [101, 101, 101, 101]])
    a = engine.Order(+1, "stop", 102, 1, oco="g", stop=99)
    b = engine.Order(-1, "stop", 98.5, 1, oco="g", stop=101.5)
    t = engine.simulate_orders(day, [a, b], cm(), mode="path")
    assert len(t) == 1 and t[0]["side"] == -1 and t[0]["reason"] == "stop" and t[0]["exit"] == 101.5


def test_path_mode_time_exit_and_gap_entry():
    day = bars([[100, 100, 100, 100], [103, 104, 102.5, 103.5], [103.5, 104, 103, 104]])
    o = engine.Order(+1, "stop", 102, 1, None, stop=99, target=None)
    t = engine.simulate_orders(day, [o], cm(slip=0.5), mode="path")[0]
    assert t["entry"] == 103.5 and t["reason"] == "time" and t["exit"] == 103.5


def test_ut_bot_trail_flips_on_reversal():
    c = np.r_[np.linspace(100, 120, 30), np.linspace(120, 100, 30)]
    st = strategies.ut_bot_trail(c, np.full(60, 1.0), key=2.0)
    assert (st[5:29] < c[5:29]).all() and (st[40:] > c[40:]).all()


def test_utbot_position_resets_daily():
    idx = pd.date_range("2025-03-10 10:00", periods=40, freq="5min").append(pd.date_range("2025-03-11 10:00", periods=40, freq="5min"))
    c = np.r_[np.linspace(100, 110, 20), np.linspace(110, 100, 20), np.linspace(100, 110, 40)]
    df = pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1.0}, index=idx)
    ut = strategies.UTBot(df, key=1.0, atr_n=5, start_min=0, latest="23:00")
    days = data.to_days(df)
    d2 = sorted(days)[1]
    pos = ut(d2, days[d2])
    assert pos[0] in (0, 1) and set(np.unique(pos)) <= {-1, 0, 1}


def test_vwap_revert_fades_stretch():
    c = np.r_[np.full(10, 100.0), np.full(5, 110.0), np.full(10, 100.0)]
    day = pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c, "volume": 1.0},
                       index=pd.date_range("2025-03-10 10:00", periods=25, freq="5min"))
    pos = strategies.VWAPRevert(k=1.0, atr_n=3, start_min=0, latest="23:00")(day.index[0], day)
    assert pos[10] == -1 and pos[15] == 0   # short on the stretch, out when price is back at VWAP


def test_opening_retest_long_signal_and_relative_bracket():
    # 20 prior days of 100-point ranges -> ADR 100; today: up 40 (>= 0.3 ADR) by 10:00, back to the open at 10:30
    days = {}
    for k, d in enumerate(pd.bdate_range("2025-01-01", periods=21)):
        idx = pd.date_range(f"{d.date()} 09:00", periods=72, freq="5min")
        base = np.full(len(idx), 1000.0)
        days[d] = pd.DataFrame({"open": base, "high": base + 50, "low": base - 50, "close": base, "volume": 1.0}, index=idx)
    d = sorted(days)[-1]
    idx = days[d].index
    c = np.full(len(idx), 1010.0)
    c[:12] = np.linspace(1000, 1040, 12)       # 09:00-09:55 excursion to 1040
    day = pd.DataFrame({"open": c, "high": c + 2, "low": c - 2, "close": c, "volume": 1.0}, index=idx)
    day.iloc[0, :4] = [1000, 1002, 999, 1001]
    i1030 = list(idx.strftime("%H:%M")).index("10:30")
    day.iloc[i1030, :4] = [1003, 1004, 999, 1006]  # touches the open (1000), closes above
    days[d] = day
    strat = strategies.OpeningRetest(days, s=0.25)
    orders = strat(d, day)
    assert orders and orders[0].side == 1 and orders[0].start == i1030 + 1
    assert orders[0].stop_dist == pytest.approx(6 + 25) and orders[0].target_dist == pytest.approx(1042 - 1006)
    tr = engine.simulate_orders(day, orders, cm())
    assert len(tr) == 1 and tr[0]["entry"] == day["open"].iloc[i1030 + 1]


def test_manifest_detects_any_change(tmp_path):
    (tmp_path / "a.csv").write_text("x")
    m = data.file_manifest(tmp_path)
    data.assert_untouched(tmp_path, m)
    (tmp_path / "a.csv").write_text("y")
    with pytest.raises(RuntimeError):
        data.assert_untouched(tmp_path, m)

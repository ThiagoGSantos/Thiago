"""Independent risk controller.

It is the only gate between any strategy (rule, ML model, symbolic formula,
adaptive ensemble) and the paper ledger. Strategies never import its
config, never see its state, and cannot change its limits: the config is
read once, frozen, and its hash is written next to every decision.

PAPER_ONLY is a module constant. There is no broker client anywhere in this
package; `assert_paper_only()` fails loudly if anyone sets an environment
variable or config key that asks for live trading.

Checks before a session (entries only):
  - kill switch: drawdown from the equity peak beyond max_drawdown -> no new
    entries until a human deletes the state file's "killed" flag
  - monthly loss limit -> no new entries for the rest of the month
  - blocked dates (earnings, ex-dividend, any date you list)
  - max quantity per order, max orders per session, latest entry time
Checks after a session is simulated:
  - daily loss limit: once the day's closed PnL reaches -daily_loss_limit,
    every later trade of that day is dropped (no new entries after the hit)
Every decision is appended to an audit log (JSONL) with its reasons.
"""
from __future__ import annotations

import hashlib
import json
import os
import tomllib
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

PAPER_ONLY = True


def assert_paper_only(cfg: dict | None = None) -> None:
    if os.environ.get("QUANTLAB_LIVE", "").strip() not in ("", "0", "false", "False"):
        raise RuntimeError("Live trading is not supported: this lab is paper-only.")
    mode = (cfg or {}).get("global", {}).get("mode", (cfg or {}).get("mode", "paper"))
    if str(mode).lower() != "paper":
        raise RuntimeError("risk.toml mode must be 'paper'; live trading is not supported.")
    if not PAPER_ONLY:
        raise RuntimeError("PAPER_ONLY was modified; refusing to run.")


class RiskController:
    def __init__(self, config_path: str | Path, symbol: str, state_path: str | Path | None = None,
                 audit_path: str | Path | None = None):
        raw = Path(config_path).read_bytes()
        cfg = tomllib.loads(raw.decode())
        assert_paper_only(cfg)
        self.config_hash = hashlib.sha256(raw).hexdigest()[:12]
        self.cfg = MappingProxyType({**cfg.get("global", {}), **cfg.get(symbol, {})})
        self.symbol = symbol
        self.blocked = {pd.Timestamp(d).normalize() for d in self.cfg.get("blocked_dates", [])}
        self.state_path = Path(state_path) if state_path else None
        self.audit_path = Path(audit_path) if audit_path else None
        self.state = {"equity": 0.0, "peak": 0.0, "killed": False, "month": "", "month_pnl": 0.0, "last_date": ""}
        if self.state_path and self.state_path.exists():
            self.state.update(json.loads(self.state_path.read_text()))

    # ------------------------------------------------------------------ helpers
    def _audit(self, date, action: str, reasons: list[str], extra: dict | None = None) -> None:
        if not self.audit_path:
            return
        rec = {"date": str(pd.Timestamp(date).date()), "symbol": self.symbol, "action": action,
               "reasons": reasons, "config": self.config_hash, **(extra or {})}
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def save(self) -> None:
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(self.state, indent=1))

    # ------------------------------------------------------------------- gates
    def __call__(self, date, proposal):
        """Pre-session check. Returns the (possibly trimmed) proposal or None."""
        assert_paper_only()
        date = pd.Timestamp(date).normalize()
        month = str(date.to_period("M"))
        if self.state["month"] != month:
            self.state["month"], self.state["month_pnl"] = month, 0.0
        reasons = []
        if self.state["killed"]:
            reasons.append("kill_switch")
        if self.state["month_pnl"] <= -float(self.cfg["monthly_loss_limit"]):
            reasons.append("monthly_loss_limit")
        if date in self.blocked:
            reasons.append("blocked_date")
        if reasons:
            self._audit(date, "block", reasons)
            return None
        max_qty = float(self.cfg["max_qty"])
        if isinstance(proposal, np.ndarray):
            self._audit(date, "pass", [], {"kind": "positions"})
            return proposal
        kept, notes = [], []
        for o in proposal:
            if o.qty > max_qty:
                notes.append(f"qty {o.qty} > max_qty {max_qty}: trimmed")
                o = replace(o, qty=max_qty)
            kept.append(o)
        # an OCO pair counts as one order: at most one of them can fill
        groups = []
        for o in kept:
            if o.oco is None or o.oco not in groups:
                groups.append(o.oco if o.oco else id(o))
        if len(groups) > int(self.cfg["max_orders_per_day"]):
            notes.append("max_orders_per_day: extra orders dropped")
            allowed = set(groups[: int(self.cfg["max_orders_per_day"])])
            kept = [o for o in kept if (o.oco if o.oco else id(o)) in allowed]
        self._audit(date, "pass", notes, {"orders": len(kept)})
        return kept

    def post(self, date, trades: list[dict], day: pd.DataFrame | None = None) -> list[dict]:
        """After simulation: enforce the daily loss limit and latest entry time; update state."""
        lim = float(self.cfg["daily_loss_limit"])
        last_entry = self.cfg.get("latest_entry", None)
        kept, run, dropped = [], 0.0, 0
        for tr in sorted(trades, key=lambda x: x["entry_time"]):
            if last_entry and pd.Timestamp(tr["entry_time"]).strftime("%H:%M") > last_entry:
                dropped += 1
                continue
            if run <= -lim:
                dropped += 1
                continue
            kept.append(tr)
            run += tr["pnl"]
        if dropped:
            self._audit(date, "drop_after", [f"{dropped} trade(s) after daily limit or latest entry"])
        s = self.state
        s["equity"] += run
        s["month_pnl"] += run
        s["peak"] = max(s["peak"], s["equity"])
        if s["peak"] - s["equity"] >= float(self.cfg["max_drawdown"]) and not s["killed"]:
            s["killed"] = True
            self._audit(date, "kill", [f"drawdown {s['peak'] - s['equity']:.2f} >= {self.cfg['max_drawdown']}"])
        s["last_date"] = str(pd.Timestamp(date).date())
        return kept

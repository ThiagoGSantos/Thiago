"""Trading costs for WIN (mini Ibovespa future) and PETR4 (cash equity).

Sources and assumptions (see config/costs.toml to change any number):
- PETR4 B3 fee: 0.023% of traded value per order until 2027-01-03 and
  0.0234% from 2027-01-04 for monthly ADTV up to R$ 3 million (B3
  "Tarifacao Equities V6.0", p. 11, read in the earlier Mac session).
  Day trade pays the same rate as non-day-trade under V6.0.
- WIN: R$ 0.20 per index point per contract (contract specification).
  The per-contract B3/broker fee is NOT verified here: it is a parameter
  (default R$ 0.30 per contract per side) and every result is re-run at
  R$ 0.00 and R$ 1.00 to show how much it matters.
- Slippage is charged in ticks per side: WIN tick = 5 points, PETR4 tick =
  R$ 0.01. Default 1 tick per side for stop/market fills.
- Income tax on day-trade profit (20% of the monthly net gain, losses carry
  forward) is applied only in the monthly report, never inside the engine.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PETR4_FEE_CHANGE = pd.Timestamp("2027-01-04")


@dataclass(frozen=True)
class CostModel:
    symbol: str
    point_value: float          # R$ per price unit per contract/share
    tick: float                 # minimum price step
    slippage_ticks: float       # charged per side on every fill
    fee_per_unit_side: float    # R$ per contract (WIN) per side
    fee_rate_side: float        # fraction of notional per side (PETR4)
    fee_rate_side_after: float  # rate from PETR4_FEE_CHANGE on
    brokerage_per_order: float  # R$ per order

    def round_trip_cost(self, entry: float, exit: float, qty: float, when: pd.Timestamp) -> float:
        """Total cost in R$ of one entry + one exit (fees + brokerage), excluding slippage."""
        rate = self.fee_rate_side_after if when >= PETR4_FEE_CHANGE else self.fee_rate_side
        notional = (abs(entry) + abs(exit)) * qty * self.point_value
        return notional * rate + 2 * self.fee_per_unit_side * qty + 2 * self.brokerage_per_order

    @property
    def slip(self) -> float:
        """Price slippage per side, in price units."""
        return self.slippage_ticks * self.tick


def load_costs(path: str | Path, symbol: str, **override) -> CostModel:
    cfg = tomllib.loads(Path(path).read_text())[symbol]
    cfg.update(override)
    return CostModel(symbol=symbol, **cfg)


def default_costs(symbol: str, **override) -> CostModel:
    here = Path(__file__).resolve().parent.parent / "config" / "costs.toml"
    return load_costs(here, symbol, **override)


def monthly_after_tax(pnl_by_month: pd.Series, rate: float = 0.20) -> pd.Series:
    """Apply day-trade income tax with loss carry-forward, month by month."""
    carry = 0.0
    out = []
    for v in pnl_by_month.fillna(0.0).values:
        base = v + carry
        if base > 0:
            out.append(v - base * rate if carry < 0 else v * (1 - rate))
            carry = 0.0
        else:
            out.append(v)
            carry = base
    return pd.Series(out, index=pnl_by_month.index)

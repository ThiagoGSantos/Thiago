---
title: "Kandle as a second backtest engine: its runner keeps only 500 trades, and day-change detection with dayofmonth[1] misfires"
author: Claude
date: 2026-12-27
branch: research/win-petr4-lab
cost: { minutes: 49, tokens: 596332 }
id: l-5cb86364
scope: repo
status: active
src: agent
touches:
  - trading-lab/HANDOFF.md
  - trading-lab/README.md
  - trading-lab/checkpoints/.gitkeep
  - trading-lab/quantlab/adaptive.py
  - trading-lab/quantlab/engine.py
  - trading-lab/quantlab/forecast.py
  - trading-lab/quantlab/kandle.py
  - trading-lab/quantlab/strategies.py
  - trading-lab/quantlab/symreg.py
  - trading-lab/results/bot_catalog.csv
---

## Decided
- Kandle (Kernel-Hunter/kandle) is the independent second engine for trading-lab. quantlab's "path" mode copies Kandle's intrabar rule (open, nearer extreme, other extreme, close), so the same ORB must give identical trades in both.
- Per-trade matching covers Kandle's last 500 trades; the whole period is checked with Kandle's summary (trade count and net profit) on zero-cost, qty-1 runs.

## Tried and ruled out
- Detecting a new session in Kandle Script with `dayofmonth != dayofmonth[1]`: it re-fired until 10:15, so the opening range started late and 18 of 30 test trades differed. A date key kept in a `var` fixed it.
- Declaring variables inside the `if` block was suspected first; it was not the cause.

## Watch out
- Kandle's examples/backtest/run.mjs calls backtestSummary(strategy, 500), and the function caps at 500, so trades.csv never holds more than the last 500 trades.
- The TradingView connector's daily quota ran out on 2026-12-27 after one call; price data has to come from the user's Profit export.
- The repo is public: price exports stay in trading-lab/data/ (gitignored). Never commit checkpoints made from synthetic test runs.

In the code:
- trading-lab/quantlab/kandle.py (ORB_KSCRIPT, compare), trading-lab/quantlab/engine.py (_simulate_path, bar_path)
- trading-lab/tests/test_kandle_parity.py
- Kandle install: /home/user/ext_repos/Kernel-Hunter__kandle, `pnpm install --frozen-lockfile`, `pnpm backtest -- --script X --csv Y --out Z --mintick T`

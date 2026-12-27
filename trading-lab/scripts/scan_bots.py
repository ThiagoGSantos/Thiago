"""Catalogue the trading logic inside cloned bot / strategy repositories.

Reads code files only (never runs anything from them) and records which
rule families each repo implements, using regex signatures. Output:
results/bot_catalog.csv (one row per repo) and results/bot_families.json
(family -> repos). The catalogue decides which families get implemented
and tested on WIN/PETR4; it is not evidence that any of them works.

Usage: python scripts/scan_bots.py /home/user/ext_repos/bots /home/user/ext_repos
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

CODE_EXT = {".py", ".js", ".ts", ".mjs", ".pine", ".mq5", ".mq4", ".cs", ".go", ".rs", ".kscript"}
MAX_BYTES = 400_000

FAMILIES = {
    "ut_bot": r"ut[\s_-]?bot|xATRTrailingStop|key[\s_]?value.*atr",
    "orb_opening_range": r"opening[\s_-]?range|\borb\b|first[\s_]\d+[\s_]?min",
    "vwap": r"\bvwap\b",
    "noise_area_intraday_momentum": r"noise[\s_-]?area|beat the market|zarattini",
    "rsi": r"\brsi\b",
    "macd": r"\bmacd\b",
    "bollinger": r"bollinger|\bbbands\b|\bbb_(upper|lower)",
    "ma_cross": r"(ema|sma)[\w\s]*cross|crossover\(|golden[\s_]cross",
    "supertrend": r"supertrend",
    "donchian_breakout": r"donchian|highest\(high|turtle",
    "ichimoku": r"ichimoku|kijun|tenkan",
    "stochastic": r"stoch(astic)?\b",
    "adx": r"\badx\b|\bdmi\b",
    "atr_stop": r"atr[\w\s]*stop|stop[\w\s]*atr|chandelier",
    "keltner": r"keltner",
    "heikin_ashi": r"heikin|heiken",
    "candlestick_patterns": r"engulfing|doji|hammer|morning[\s_]star",
    "smc_ict": r"order[\s_]?block|fair[\s_]value[\s_]gap|\bfvg\b|liquidity[\s_]sweep|\bbos\b|choch",
    "mean_reversion_zscore": r"z[\s_-]?score|mean[\s_-]?reversion",
    "pairs_cointegration": r"cointegrat|pairs?[\s_]trad",
    "grid": r"\bgrid[\s_](trad|bot|strategy|level)",
    "dca": r"\bdca\b|dollar[\s_]cost",
    "martingale": r"martingale|double[\s_]down|anti[\s_-]?martingale",
    "volume_profile": r"volume[\s_]profile|\bpoc\b|value[\s_]area",
    "order_flow": r"order[\s_]?flow|footprint|cumulative[\s_]delta|\bcvd\b|imbalance",
    "time_of_day_filter": r"session[\s_](start|end|filter)|trading[\s_]hours|time[\s_]filter|hour\s*[<>]=?\s*\d",
    "kelly_sizing": r"kelly",
    "trailing_stop": r"trailing[\s_-]?stop|trail_(points|offset|stop)",
    "ml_tree": r"xgboost|lightgbm|catboost|randomforest|gradientboost",
    "ml_linear": r"logisticregression|\bsvm\b|\bsvc\(",
    "deep_learning": r"\btorch\b|tensorflow|keras|\blstm\b|transformer|\bgru\b",
    "reinforcement_learning": r"stable_baselines|gymnasium|\bgym\.|\bppo\b|\bdqn\b|q[\s_-]learning",
    "llm_agent": r"openai|anthropic|\bgrok\b|\bxai\b|gemini|deepseek|ollama|llm",
    "ts_foundation_model": r"kronos|chronos|timesfm|moirai|lag-llama|timegpt",
    "regime_hmm": r"hmm|hidden[\s_]markov|regime",
    "kalman": r"kalman",
    "sentiment_news": r"sentiment|finbert|news[\s_]?api",
    "backtest_engine": r"backtrader|vectorbt|zipline|backtesting\.py|\bbacktest\(",
    "live_broker_api": r"place_order|create_order|submit_order|ccxt|alpaca|ib_insync|binance\.client",
    "b3_brazil": r"\bb3\b|bovespa|\bwin[\s$]?(fut|n)\b|winfut|\bwdo\b|petr4|mt5|metatrader",
}


GLOBS = [f"*{e}" for e in sorted(CODE_EXT)]


def rg_files(root: Path, regex: str) -> list[str]:
    """Files under root matching regex (ripgrep, case-insensitive, code files only)."""
    cmd = ["rg", "-l", "-i", "--no-messages", "--max-filesize", "400K", "-g", "!node_modules"]
    for g in GLOBS:
        cmd += ["-g", g]
    cmd += ["-e", regex, str(root)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return [ln for ln in r.stdout.splitlines() if ln]


def repo_of(path: str, root: Path) -> str | None:
    rel = Path(path).relative_to(root).parts
    return rel[0] if rel and "__" in rel[0] else None


def main(roots: list[str]) -> None:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    nfiles: dict[str, int] = defaultdict(int)
    for root in map(Path, roots):
        for f in rg_files(root, "."):
            r = repo_of(f, root)
            if r:
                nfiles[r] += 1
        for fam, rx in FAMILIES.items():
            for f in rg_files(root, rx):
                r = repo_of(f, root)
                if r:
                    counts[r][fam] += 1
    repos = sorted(set(nfiles) | set(counts))
    df = pd.DataFrame([{"repo": r.replace("__", "/", 1), "files": nfiles.get(r, 0), **counts.get(r, {})} for r in repos]).fillna(0)
    cols = ["repo", "files"] + [k for k in FAMILIES if k in df.columns]
    df = df[cols]
    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "bot_catalog.csv", index=False)
    fam = {k: sorted(df.loc[df[k] > 0, "repo"].tolist()) for k in FAMILIES if k in df.columns}
    (out / "bot_families.json").write_text(json.dumps(fam, indent=1))
    print(f"{len(df)} repos scanned, {int(df['files'].sum())} code files")
    for k, v in sorted(fam.items(), key=lambda x: -len(x[1])):
        print(f"{k:32s} {len(v)}")


if __name__ == "__main__":
    main(sys.argv[1:])

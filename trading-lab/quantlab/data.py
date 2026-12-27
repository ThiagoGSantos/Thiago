"""Load and check OHLCV bars exported from Profit/B3 (semicolon CSV, decimal comma).

The loader accepts the column names seen in Brazilian exports (data, hora,
abertura, maxima, minima, fechamento, volume, quantidade, ...) and English
ones. It detects whether numbers use a decimal comma before parsing, so
"41,34" and "41.34" are both read as 41.34 and "120.345,00" as 120345.0.
Times are B3 wall-clock (America/Sao_Paulo) and kept naive.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ALIASES = {
    "datetime": {"datetime", "timestamp", "data_hora", "datahora", "time_stamp"},
    "date": {"data", "date", "dia"},
    "time": {"hora", "time", "horario"},
    "open": {"abertura", "open", "abert", "o"},
    "high": {"maxima", "max", "high", "h", "maximo"},
    "low": {"minima", "min", "low", "l", "minimo"},
    "close": {"fechamento", "close", "fech", "ultimo", "c", "ult"},
    "volume": {"volume", "vol", "volume_financeiro", "financeiro", "v"},
    "trades": {"negocios", "trades", "numero_de_negocios", "n_negocios"},
    "qty": {"quantidade", "qtd", "qty", "quantity"},
}


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")
    return s


def _map_columns(cols: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in cols:
        n = _norm(c)
        for key, names in ALIASES.items():
            if n in names and key not in out.values():
                out[c] = key
                break
    return out


def sniff_decimal(sample_lines: list[str], sep: str) -> str:
    """Return ',' when numeric fields use a decimal comma, else '.'."""
    comma = dot_only = 0
    for line in sample_lines[1:]:
        for tok in line.strip().split(sep):
            t = tok.strip().strip('"')
            if re.fullmatch(r"-?\d{1,3}(\.\d{3})*,\d+|-?\d+,\d+", t):
                comma += 1
            elif re.fullmatch(r"-?\d+\.\d+", t):
                dot_only += 1
    return "," if comma >= dot_only and comma > 0 else "."


def read_bars(path: str | Path) -> pd.DataFrame:
    """Read one export file into a DataFrame indexed by naive datetime.

    Columns returned: open, high, low, close, volume (volume may be NaN).
    """
    path = Path(path)
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig", errors="replace") if raw[:3] == b"\xef\xbb\xbf" else raw.decode("utf-8", errors="replace")
    if "\ufffd" in text[:5000]:
        text = raw.decode("latin-1")
    lines = text.splitlines()
    head = [ln for ln in lines[:200] if ln.strip()]
    sep = ";" if head and head[0].count(";") >= head[0].count(",") else ","
    dec = sniff_decimal(head, sep) if sep == ";" else "."
    from io import StringIO

    df = pd.read_csv(
        StringIO(text), sep=sep, decimal=dec, thousands="." if dec == "," else None, dtype=str
    )
    mapping = _map_columns(list(df.columns))
    df = df.rename(columns=mapping)
    need = {"open", "high", "low", "close"}
    if not need.issubset(df.columns):
        raise ValueError(f"{path.name}: missing OHLC columns; found {list(df.columns)}")
    if "datetime" in df.columns:
        ts = pd.to_datetime(df["datetime"], dayfirst=True, errors="coerce")
    elif "date" in df.columns and "time" in df.columns:
        ts = pd.to_datetime(df["date"].str.strip() + " " + df["time"].str.strip(), dayfirst=True, errors="coerce")
    elif "date" in df.columns:
        ts = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    else:
        raise ValueError(f"{path.name}: no date column; found {list(df.columns)}")

    def num(col: str) -> pd.Series:
        s = df[col].astype(str).str.strip().str.strip('"')
        if dec == ",":
            s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
        return pd.to_numeric(s, errors="coerce")

    out = pd.DataFrame({k: num(k) for k in ["open", "high", "low", "close"]})
    vol_col = "qty" if "qty" in df.columns else ("volume" if "volume" in df.columns else None)
    out["volume"] = num(vol_col) if vol_col else np.nan
    out.index = pd.DatetimeIndex(ts, name="dt")
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("America/Sao_Paulo").tz_localize(None)
    out = out[~out.index.isna()].sort_index()
    return out


@dataclass
class QualityReport:
    rows: int
    first: str
    last: str
    days: int
    duplicates: int
    bad_ohlc: int
    nonpositive: int
    big_jumps: list[str] = field(default_factory=list)
    sha256: str = ""

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def clean_bars(df: pd.DataFrame, jump_sigma: float = 12.0) -> tuple[pd.DataFrame, QualityReport]:
    """Drop duplicates / impossible bars and flag suspicious intraday jumps.

    A jump is flagged (not removed) when a bar-to-bar log return inside the
    same day exceeds `jump_sigma` robust standard deviations. Flagged days
    are listed so a human can decide; the 2026-01-06 PETR4 1-minute glitch
    found earlier is the kind of thing this catches.
    """
    dups = int(df.index.duplicated().sum())
    d = df[~df.index.duplicated(keep="last")].copy()
    nonpos = int((d[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
    hi = d[["open", "close", "high"]].max(axis=1)
    lo = d[["open", "close", "low"]].min(axis=1)
    bad = int(((d["high"] < hi - 1e-9) | (d["low"] > lo + 1e-9)).sum())
    d["high"], d["low"] = hi, lo
    jumps: list[str] = []
    if len(d) > 50:
        r = np.log(d["close"]).diff()
        same_day = d.index.normalize() == d.index.to_series().shift().dt.normalize()
        r = r.where(same_day)
        mad = np.nanmedian(np.abs(r - np.nanmedian(r))) * 1.4826
        if mad > 0:
            flag = np.abs(r) > jump_sigma * mad
            jumps = sorted({str(t.date()) for t in d.index[flag.fillna(False).values]})
    h = hashlib.sha256(pd.util.hash_pandas_object(d, index=True).values.tobytes()).hexdigest()[:16]
    rep = QualityReport(
        rows=len(d), first=str(d.index.min()), last=str(d.index.max()),
        days=int(d.index.normalize().nunique()), duplicates=dups, bad_ohlc=bad,
        nonpositive=nonpos, big_jumps=jumps, sha256=h,
    )
    return d, rep


def to_days(df: pd.DataFrame) -> dict[pd.Timestamp, pd.DataFrame]:
    """Split intraday bars into per-session frames keyed by date."""
    return {k: g for k, g in df.groupby(df.index.normalize())}


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample intraday bars within each session (labels on bar start)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    parts = [g.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open"]) for _, g in df.groupby(df.index.normalize())]
    return pd.concat(parts) if parts else df.iloc[:0]


def bar_minutes(df: pd.DataFrame) -> float:
    """Median spacing between bars in minutes (same-day pairs only)."""
    idx = df.index
    dt = pd.Series(idx[1:] - idx[:-1]).dt.total_seconds() / 60
    same = idx[1:].normalize() == idx[:-1].normalize()
    return float(np.median(dt[same])) if same.any() else float("nan")


def file_manifest(folder: str | Path) -> dict[str, str]:
    """SHA-256 of every file under folder (relative path -> hash). Read-only."""
    folder = Path(folder)
    out = {}
    for f in sorted(folder.rglob("*")):
        if f.is_file():
            h = hashlib.sha256()
            with f.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            out[str(f.relative_to(folder))] = h.hexdigest()
    return out


def assert_untouched(folder: str | Path, before: dict[str, str]) -> None:
    """Fail loudly if any original export file was added, removed or changed."""
    after = file_manifest(folder)
    if after != before:
        changed = sorted(set(before) ^ set(after) | {k for k in before if after.get(k) != before[k]})
        raise RuntimeError(f"original export changed during the run: {changed[:10]}")

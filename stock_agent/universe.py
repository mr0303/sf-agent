"""Which stocks to cover: the current S&P 500 members.

Sources, tried in order:
1. Wikipedia's S&P 500 table (most current).
2. The open "datasets/s-and-p-500-companies" CSV on GitHub (built from Wikipedia).
3. A snapshot saved in this repo (last resort, may be out of date).
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CSV_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/"
    "main/data/constituents.csv"
)
SNAPSHOT = Path(__file__).parent / "data" / "sp500_snapshot.csv"
HEADERS = {"User-Agent": "stock-agent/1.0 (personal research script)"}


def to_yahoo(symbol: str) -> str:
    """Yahoo writes share classes with a dash: BRK.B -> BRK-B."""
    return str(symbol).strip().upper().replace(".", "-")


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in df.columns}
    out = pd.DataFrame(
        {
            "ticker": df[cols["symbol"]].map(to_yahoo),
            "name": df[cols["security"]].astype(str).str.strip(),
            "sector": df[cols["gics sector"]].astype(str).str.strip(),
        }
    )
    if "cik" in cols:
        out["cik"] = pd.to_numeric(df[cols["cik"]], errors="coerce").astype("Int64")
    out = out[out["ticker"].str.len() > 0].drop_duplicates("ticker")
    if len(out) < 400:
        raise ValueError(f"only {len(out)} tickers found, expected about 500")
    return out.sort_values("ticker").reset_index(drop=True)


def _from_wikipedia() -> pd.DataFrame:
    html = requests.get(WIKI_URL, headers=HEADERS, timeout=30)
    html.raise_for_status()
    tables = pd.read_html(io.StringIO(html.text))
    for t in tables:
        names = {str(c).lower().strip() for c in t.columns}
        if {"symbol", "security", "gics sector"} <= names:
            return _clean(t)
    raise ValueError("S&P 500 table not found on the Wikipedia page")


def _from_github_csv() -> pd.DataFrame:
    r = requests.get(CSV_URL, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return _clean(pd.read_csv(io.StringIO(r.text)))


def _from_snapshot() -> pd.DataFrame:
    return _clean(pd.read_csv(SNAPSHOT))


def load_sp500() -> tuple[pd.DataFrame, str]:
    """Return (table with ticker / name / sector, name of the source used)."""
    for label, fn in (
        ("Wikipedia", _from_wikipedia),
        ("GitHub S&P 500 dataset", _from_github_csv),
        ("saved snapshot in this repo (may be out of date)", _from_snapshot),
    ):
        try:
            df = fn()
            log.info("S&P 500 list: %d tickers from %s", len(df), label)
            return df, label
        except Exception as exc:  # try the next source
            log.warning("S&P 500 list from %s failed: %s", label, exc)
    raise RuntimeError("could not load the S&P 500 list from any source")

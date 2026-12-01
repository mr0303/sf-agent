"""Getting the data.

- Prices, volumes, company facts, analyst targets, news: Yahoo Finance (yfinance).
- Interest rates: FRED (Federal Reserve Bank of St. Louis).
- Demo mode: made-up prices, so the program can be tested with no internet.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)


@dataclass
class Prices:
    close: pd.DataFrame        # adjusted for splits and dividends (for returns)
    close_split: pd.DataFrame  # adjusted for splits only (for market value)
    volume: pd.DataFrame
    splits: pd.DataFrame       # split ratio on split days, 0 on other days

MARKET_TICKERS = ["SPY", "^VIX"]
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


# --------------------------------------------------------------------------
# Prices (Yahoo Finance)
# --------------------------------------------------------------------------
def download_prices(
    tickers: list[str], years: float = 10, chunk: int = 50, pause: float = 1.0
) -> Prices:
    """Daily prices, volume and stock splits for each ticker."""
    import yfinance as yf

    start = (dt.date.today() - dt.timedelta(days=int(years * 365.25) + 5)).isoformat()
    parts: dict[str, list] = {"adj": [], "close": [], "volume": [], "splits": []}
    tickers = list(dict.fromkeys(tickers))
    for i in range(0, len(tickers), chunk):
        part = tickers[i : i + chunk]
        df = None
        for attempt in range(3):
            try:
                df = yf.download(
                    part,
                    start=start,
                    auto_adjust=False,
                    actions=True,
                    progress=False,
                    threads=True,
                    group_by="column",
                )
                if df is not None and not df.empty:
                    break
            except Exception as exc:
                log.warning("Yahoo download failed (try %d): %s", attempt + 1, exc)
            time.sleep(5 * (attempt + 1))
        if df is None or df.empty:
            log.warning("no data for tickers %s ... %s", part[0], part[-1])
            continue
        if not isinstance(df.columns, pd.MultiIndex):  # single ticker, old layout
            df = pd.concat({part[0]: df}, axis=1).swaplevel(axis=1)
        top = set(df.columns.get_level_values(0))
        parts["close"].append(df["Close"])
        parts["adj"].append(df["Adj Close"] if "Adj Close" in top else df["Close"])
        parts["volume"].append(df["Volume"])
        if "Stock Splits" in top:
            parts["splits"].append(df["Stock Splits"])
        log.info("prices: %d / %d tickers", min(i + chunk, len(tickers)), len(tickers))
        time.sleep(pause)

    if not parts["adj"]:
        raise RuntimeError(
            "Yahoo Finance returned no price data. It may be blocking or "
            "rate-limiting this machine. Try again later."
        )
    close = _tidy(pd.concat(parts["adj"], axis=1))
    close_split = _tidy(pd.concat(parts["close"], axis=1)).reindex_like(close)
    volume = _tidy(pd.concat(parts["volume"], axis=1)).reindex_like(close)
    if parts["splits"]:
        splits = _tidy(pd.concat(parts["splits"], axis=1)).reindex_like(close).fillna(0.0)
    else:
        log.warning("Yahoo gave no stock split data; market values may be off for split stocks")
        splits = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    return Prices(close, close_split, volume, splits)


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, ~df.columns.duplicated()].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    df.index.name, df.columns.name = "date", "ticker"
    return df.astype(float)


# --------------------------------------------------------------------------
# Company facts, analyst views and news (Yahoo Finance)
# --------------------------------------------------------------------------
def _news(items, limit: int = 3) -> list[dict]:
    out = []
    for it in items or []:
        c = it.get("content") if isinstance(it.get("content"), dict) else it
        title = c.get("title")
        url = (
            (c.get("canonicalUrl") or {}).get("url")
            or (c.get("clickThroughUrl") or {}).get("url")
            or it.get("link")
        )
        pub = (c.get("provider") or {}).get("displayName") or it.get("publisher")
        when = c.get("pubDate") or c.get("displayTime")
        if not when and it.get("providerPublishTime"):
            when = dt.datetime.fromtimestamp(
                it["providerPublishTime"], dt.timezone.utc
            ).isoformat()
        if title and url:
            out.append(
                {"title": title, "url": url, "publisher": pub or "", "date": str(when or "")[:10]}
            )
        if len(out) >= limit:
            break
    return out


def _earnings_date(cal) -> str | None:
    try:
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if dates:
            d = dates[0] if isinstance(dates, (list, tuple)) else dates
            return pd.Timestamp(d).date().isoformat()
    except Exception:
        pass
    return None


def enrich(tickers: list[str], pause: float = 0.4) -> dict[str, dict]:
    """Extra facts from Yahoo Finance for a short list of tickers.

    Every field is optional. If Yahoo does not answer, the field is left out.
    """
    import yfinance as yf

    out: dict[str, dict] = {}
    for t in tickers:
        row: dict = {}
        tk = yf.Ticker(t)
        try:
            info = tk.info or {}
            for key, src in (
                ("analyst_target", "targetMeanPrice"),
                ("n_analysts", "numberOfAnalystOpinions"),
                ("rating", "recommendationKey"),
                ("pe_trailing", "trailingPE"),
                ("pe_forward", "forwardPE"),
                ("market_cap", "marketCap"),
            ):
                if info.get(src) is not None:
                    row[key] = info[src]
        except Exception as exc:
            log.debug("info failed for %s: %s", t, exc)
        try:
            ed = _earnings_date(tk.calendar)
            if ed:
                row["earnings_date"] = ed
        except Exception as exc:
            log.debug("calendar failed for %s: %s", t, exc)
        try:
            row["news"] = _news(tk.news)
        except Exception as exc:
            log.debug("news failed for %s: %s", t, exc)
        out[t] = row
        time.sleep(pause)
    return out


# --------------------------------------------------------------------------
# Earnings history: analyst EPS estimate vs actual (Yahoo Finance)
# --------------------------------------------------------------------------
def _clean_num(s) -> pd.Series:
    s = pd.Series(s)
    if s.dtype == object:
        s = s.astype(str).str.replace("%", "", regex=False).str.replace("+", "", regex=False)
    return pd.to_numeric(s, errors="coerce")


def _fetch_earnings(ticker: str) -> pd.DataFrame | None:
    import yfinance as yf

    df = yf.Ticker(ticker).get_earnings_dates(limit=100)
    if df is None or df.empty:
        return None
    df = df.reset_index()
    when = pd.to_datetime(df.iloc[:, 0], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    return pd.DataFrame({
        "date": when,
        "estimate": _clean_num(df.get("EPS Estimate")).to_numpy(),
        "reported": _clean_num(df.get("Reported EPS")).to_numpy(),
        "surprise": _clean_num(df.get("Surprise(%)")).to_numpy(),
    }).dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def yahoo_earnings(tickers: list[str], cache_dir: str | Path, max_age_days: float = 3,
                   workers: int = 3) -> dict[str, pd.DataFrame]:
    """Past and upcoming earnings for each ticker, with EPS estimate and actual.

    Cached. A ticker is fetched again when its cache is old, or when an
    expected earnings date has passed (so new results show up quickly).
    """
    folder = Path(cache_dir) / "yahoo_earnings"
    folder.mkdir(parents=True, exist_ok=True)
    index_path = folder / "index.json"
    try:
        index = json.loads(index_path.read_text())
    except Exception:
        index = {}
    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert("America/New_York").tz_localize(None).normalize()
    out, todo = {}, []
    for t in tickers:
        path = folder / f"{t}.csv"
        cached = None
        if path.exists():
            cached = pd.read_csv(path, parse_dates=["date"])
            out[t] = cached
        stamp = index.get(t)
        old = not stamp or now - pd.Timestamp(stamp) > pd.Timedelta(days=max_age_days)
        missed = cached is not None and (
            (cached["reported"].isna()) & (cached["date"] < today)
            & (cached["date"] > today - pd.Timedelta(days=30))).any()
        if old or missed:
            todo.append(t)

    tried = failed = 0
    stop = False

    def one(t):
        if stop:
            return t, None, True
        try:
            time.sleep(0.3)
            return t, _fetch_earnings(t), False
        except Exception as exc:
            log.debug("Yahoo earnings %s: %s", t, exc)
            return t, None, False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(one, t) for t in todo]):
            t, df, skipped = fut.result()
            if skipped:
                continue
            tried += 1
            if df is None or df.empty:
                failed += 1
            else:
                df.to_csv(folder / f"{t}.csv", index=False)
                out[t] = df
                index[t] = now.isoformat()
            if tried >= 20 and failed / tried > 0.9 and not stop:
                stop = True
                log.warning("Yahoo earnings history is not answering; skipping the rest")
            if tried % 100 == 0:
                log.info("Yahoo earnings: %d / %d fetched", tried, len(todo))
    index_path.write_text(json.dumps(index))
    log.info("Yahoo earnings: %d tickers have data (%d fetched now, %d failed)",
             len(out), tried - failed, failed)
    return out


# --------------------------------------------------------------------------
# Interest rates (FRED)
# --------------------------------------------------------------------------
def fred_latest(series: str) -> tuple[float, str] | None:
    """Latest value of a FRED series, e.g. DGS10 = 10-year Treasury yield."""
    try:
        r = requests.get(FRED_CSV.format(series=series), timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = ["date", "value"]
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna()
        last = df.iloc[-1]
        return float(last["value"]), str(last["date"])
    except Exception as exc:
        log.warning("FRED %s failed: %s", series, exc)
        return None


# --------------------------------------------------------------------------
# Demo data (no internet needed)
# --------------------------------------------------------------------------
def demo_prices(
    n_tickers: int = 120, years: float = 8, seed: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Made-up prices with a small, slow-moving trend in each stock.

    Returns (close, volume, universe table). SPY is included as the market.
    """
    rng = np.random.default_rng(seed)
    days = int(years * 252)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    sectors = ["Tech", "Health", "Finance", "Energy", "Staples", "Industrials"]
    tickers = [f"DEMO{i:03d}" for i in range(n_tickers)]
    sector_of = rng.choice(sectors, n_tickers)

    market = rng.normal(0.0004, 0.010, days)
    sector_ret = {s: rng.normal(0, 0.005, days) for s in sectors}
    beta = rng.uniform(0.6, 1.5, n_tickers)
    idio = rng.uniform(0.010, 0.025, n_tickers)

    # slow-moving hidden trend: this is what a momentum signal can pick up
    trend = np.zeros((days, n_tickers))
    shock = rng.normal(0, 0.00012, (days, n_tickers))
    for t in range(1, days):
        trend[t] = 0.995 * trend[t - 1] + shock[t]

    rets = np.empty((days, n_tickers))
    for j in range(n_tickers):
        rets[:, j] = (
            beta[j] * market
            + sector_ret[sector_of[j]]
            + trend[:, j]
            + rng.normal(0, idio[j], days)
        )
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=tickers
    )
    close["SPY"] = 400 * np.exp(np.cumsum(market))
    volume = pd.DataFrame(
        rng.lognormal(14, 0.4, (days, n_tickers + 1)), index=dates, columns=close.columns
    )
    close.index.name = volume.index.name = "date"
    close.columns.name = volume.columns.name = "ticker"
    universe = pd.DataFrame(
        {"ticker": tickers, "name": [f"Demo Company {i}" for i in range(n_tickers)],
         "sector": sector_of}
    )
    return close, volume, universe

"""Getting the data.

- Prices, volumes, company facts, analyst targets, news: Yahoo Finance (yfinance).
- Interest rates: FRED (Federal Reserve Bank of St. Louis).
- Demo mode: made-up prices, so the program can be tested with no internet.
"""
from __future__ import annotations

import datetime as dt
import io
import logging
import time

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

MARKET_TICKERS = ["SPY", "^VIX"]
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


# --------------------------------------------------------------------------
# Prices (Yahoo Finance)
# --------------------------------------------------------------------------
def download_prices(
    tickers: list[str], years: float = 10, chunk: int = 50, pause: float = 1.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily adjusted close and volume for each ticker. Returns (close, volume)."""
    import yfinance as yf

    start = (dt.date.today() - dt.timedelta(days=int(years * 365.25) + 5)).isoformat()
    closes, volumes = [], []
    tickers = list(dict.fromkeys(tickers))
    for i in range(0, len(tickers), chunk):
        part = tickers[i : i + chunk]
        df = None
        for attempt in range(3):
            try:
                df = yf.download(
                    part,
                    start=start,
                    auto_adjust=True,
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
        closes.append(df["Close"])
        volumes.append(df["Volume"])
        log.info("prices: %d / %d tickers", min(i + chunk, len(tickers)), len(tickers))
        time.sleep(pause)

    if not closes:
        raise RuntimeError(
            "Yahoo Finance returned no price data. It may be blocking or "
            "rate-limiting this machine. Try again later."
        )
    close = _tidy(pd.concat(closes, axis=1))
    volume = _tidy(pd.concat(volumes, axis=1)).reindex_like(close)
    return close, volume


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

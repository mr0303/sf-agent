"""Run everything, start to finish."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, model, report, universe

log = logging.getLogger(__name__)


def live_scorecard(out_dir: Path, close: pd.DataFrame, top_n: int = 20, max_files: int = 60) -> dict | None:
    """Compare old saved forecasts with what really happened since."""
    files = sorted((Path(out_dir) / "history").glob("*.csv"))
    rows = []
    for f in files[-(max_files + model.HORIZON + 10):]:
        try:
            day = pd.Timestamp(f.stem)
        except ValueError:
            continue
        if day not in close.index:
            continue
        pos = close.index.get_loc(day)
        if pos + model.HORIZON >= len(close):
            continue  # not a month old yet
        old = pd.read_csv(f, index_col="ticker")
        real = (close.iloc[pos + model.HORIZON] / close.iloc[pos] - 1).reindex(old.index)
        ok = real.notna() & old["price"].gt(0)
        old, real = old[ok], real[ok]
        if len(old) < 30:
            continue
        ranked = old.sort_values("score", ascending=False)
        n = min(top_n, max(5, len(old) // 10))
        lo, hi = old["low"] / old["price"] - 1, old["high"] / old["price"] - 1
        said_up = old["p_up"] > 0.55
        rows.append({
            "day": day.date().isoformat(),
            "ic": old["score"].rank().corr(real.rank()),
            "top_vs_all": real.reindex(ranked.index[:n]).mean() - real.mean(),
            "range_hit": ((real >= lo) & (real <= hi)).mean(),
            "up_hit": (real[said_up] > 0).mean() if said_up.any() else np.nan,
        })
    if not rows:
        return None
    df = pd.DataFrame(rows).tail(max_files)
    return {
        "snapshots": len(df), "first": df["day"].iloc[0], "last": df["day"].iloc[-1],
        "ic": df["ic"].mean(), "top_vs_all": df["top_vs_all"].mean(),
        "range_hit": df["range_hit"].mean(), "up_hit": df["up_hit"].mean(), "top_n": top_n,
    }


def market_backdrop(market: pd.DataFrame, demo: bool) -> list[list[str]]:
    rows = []
    if "SPY" in market and market["SPY"].notna().sum() > 30:
        spy = market["SPY"].dropna()
        rows.append(["S&P 500 fund (SPY)", f"{report.money(spy.iloc[-1])}, "
                     f"{report.pct(spy.iloc[-1] / spy.iloc[-22] - 1)} in the last month",
                     "made-up demo data" if demo else "Yahoo Finance"])
    if "^VIX" in market and market["^VIX"].notna().any():
        vix = market["^VIX"].dropna().iloc[-1]
        mood = "calm" if vix < 16 else "normal" if vix < 22 else "nervous" if vix < 30 else "fearful"
        rows.append(["Fear gauge (VIX)", f"{vix:.1f} ({mood})", "Yahoo Finance"])
    if not demo:
        ten, two = data.fred_latest("DGS10"), data.fred_latest("DGS2")
        if ten:
            rows.append(["10-year US Treasury yield", f"{ten[0]:.2f}% ({ten[1]})", "FRED"])
        if two:
            rows.append(["2-year US Treasury yield", f"{two[0]:.2f}% ({two[1]})", "FRED"])
        if ten and two:
            gap = ten[0] - two[0]
            rows.append(["10-year minus 2-year", f"{gap:+.2f} points "
                         f"({'normal' if gap > 0 else 'inverted, often a slowdown warning'})", "FRED"])
    return rows


def run(
    out_dir: str | Path = "reports", years: float = 10, top_n: int = 20,
    limit: int | None = None, extra_tickers: list[str] | None = None,
    demo: bool = False, enrich: bool = True,
) -> dict:
    out_dir = Path(out_dir)
    extra_tickers = [universe.to_yahoo(t) for t in (extra_tickers or [])]

    if demo:
        close_all, volume_all, uni = data.demo_prices(years=min(years, 8))
        source, label = "made-up demo data", "DEMO DATA"
    else:
        uni, source = universe.load_sp500()
        if limit:
            uni = uni.head(limit)
        for t in extra_tickers:
            if t not in set(uni["ticker"]):
                uni.loc[len(uni)] = {"ticker": t, "name": t, "sector": "Other (added by you)"}
        label = "S&P 500" if not limit else f"first {limit} S&P 500 stocks (test run)"
        tickers = uni["ticker"].tolist()
        close_all, volume_all = data.download_prices(tickers + data.MARKET_TICKERS, years=years)
        got = len(set(tickers) & set(close_all.columns))
        log.info("got prices for %d of %d tickers", got, len(tickers))
        if got < 0.6 * len(tickers):
            raise RuntimeError(
                f"Yahoo Finance only returned {got} of {len(tickers)} tickers. "
                "Stopping so a half-empty report is not published."
            )

    uni = uni.set_index("ticker")
    stock_cols = [c for c in close_all.columns if c in uni.index]
    market = close_all[[c for c in data.MARKET_TICKERS if c in close_all.columns]]
    close, volume = close_all[stock_cols], volume_all[stock_cols]

    # drop days where almost nothing traded (holidays that slipped in), fill tiny gaps
    busy = close.notna().mean(axis=1) > 0.5
    close, volume, market = close[busy].ffill(limit=3), volume[busy].ffill(limit=3), market[busy].ffill(limit=3)
    as_of = close.index[-1]

    panel = model.build_panel(
        close, volume, uni["sector"], market["SPY"] if "SPY" in market else None
    )
    log.info("testing the model on history ...")
    bt = model.walk_forward(panel, top_n=top_n)
    log.info("back-test: rank correlation %.3f over %d months",
             bt.summary["ic_mean"], bt.summary["months"])
    preds = model.forecast_latest(panel, bt)
    preds.insert(0, "name", uni["name"].reindex(preds.index))
    preds.insert(1, "sector", uni["sector"].reindex(preds.index))

    picks = list(preds.head(top_n).index) + list(preds.tail(top_n).index)
    picks += [t for t in extra_tickers if t in preds.index and t not in picks]
    extra = data.enrich(picks) if (enrich and not demo) else {}

    scorecard = live_scorecard(out_dir, close, top_n=top_n)
    meta = {"as_of": as_of, "universe_label": label, "universe_source": source, "demo": demo}
    md = report.build_markdown(preds, bt, extra, market_backdrop(market, demo),
                               scorecard, meta, top_n=top_n)
    paths = report.write_outputs(out_dir, md, preds, extra, as_of)
    log.info("report written to %s", paths["report"])
    return {"preds": preds, "backtest": bt, "paths": paths, "as_of": as_of, "extra": extra}


def show(tickers: list[str], out_dir: str | Path = "reports") -> str:
    """Look up tickers in the latest saved forecast."""
    path = Path(out_dir) / "latest.csv"
    if not path.exists():
        return f"No forecast found at {path}. Run `python -m stock_agent run` first."
    df = pd.read_csv(path, index_col="ticker")
    lines = [f"Forecast from prices as of {df['as_of'].iloc[0]} ({len(df)} stocks ranked)", ""]
    for raw in tickers:
        t = universe.to_yahoo(raw)
        if t not in df.index:
            lines.append(f"{t}: not in the latest forecast. Add it with "
                         f"`python -m stock_agent run --extra {t}`.")
            continue
        r = df.loc[t]
        lines += [
            f"{t} — {r['name']} ({r['sector']})",
            f"  Rank:                 {int(r['rank'])} of {len(df)}",
            f"  Price now:            {report.money(r['price'])}",
            f"  Expected in 1 month:  {report.money(r['exp_price'])} ({report.pct(r['exp_return'])})",
            f"  Likely range (8/10):  {report.money(r['low'])} to {report.money(r['high'])}",
            f"  Chance up:            {report.pct(r['p_up'], 0, sign=False)}",
            f"  Vs average stock:     {report.pct(r['vs_market'])}",
            f"  Why:                  {r['why']}",
            "",
        ]
    lines.append(report.DISCLAIMER)
    return "\n".join(lines)

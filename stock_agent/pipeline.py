"""Run everything, start to finish."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, fundamentals, model, report, sec, universe

log = logging.getLogger(__name__)


def live_scorecard(out_dir: Path, close: pd.DataFrame, top_n: int = 20, max_files: int = 60,
                   suffix: str = "") -> dict | None:
    """Compare old saved forecasts with what really happened since.
    suffix: "" for 1 month, "_2m" / "_3m" for the longer forecasts."""
    horizon = model.HORIZONS[suffix]
    cols = {"low": f"low{suffix}", "high": f"high{suffix}", "p_up": f"p_up{suffix}", "score": f"score{suffix}"}
    files = sorted((Path(out_dir) / "history").glob("*.csv"))
    rows = []
    for f in files[-(max_files + horizon + 10):]:
        try:
            day = pd.Timestamp(f.stem)
        except ValueError:
            continue
        if day not in close.index:
            continue
        pos = close.index.get_loc(day)
        if pos + horizon >= len(close):
            continue  # not old enough yet
        old = pd.read_csv(f, index_col="ticker")
        if not set(cols.values()) <= set(old.columns):
            continue  # made before this forecast existed
        old = old[["price"] + list(cols.values())].rename(columns={v: k for k, v in cols.items()})
        real = (close.iloc[pos + horizon] / close.iloc[pos] - 1).reindex(old.index)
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
        "horizon": model.HORIZON_NAME[suffix],
    }


def drop_unfinished_day(prices: data.Prices, demo: bool = False,
                        now: pd.Timestamp | None = None) -> data.Prices:
    """If the US market is still open today, drop today's partial prices."""
    if demo:
        return prices
    now = now or pd.Timestamp.now(tz="America/New_York")
    today = now.tz_localize(None).normalize()
    if prices.close.index[-1] == today and (now.hour, now.minute) < (16, 20):
        log.info("US market still open: using prices up to the last full trading day")
        keep = prices.close.index < today
        return data.Prices(prices.close[keep], prices.close_split[keep],
                           prices.volume[keep], prices.splits[keep])
    return prices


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
    demo: bool = False, enrich: bool = True, use_fundamentals: bool = True,
    cache_dir: str | Path = ".cache",
) -> dict:
    out_dir = Path(out_dir)
    extra_tickers = [universe.to_yahoo(t) for t in (extra_tickers or [])]

    if demo:
        close_all, volume_all, uni = data.demo_prices(years=min(years, 8))
        prices = data.Prices(close_all, close_all.copy(), volume_all,
                             pd.DataFrame(0.0, index=close_all.index, columns=close_all.columns))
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
        prices = data.download_prices(tickers + data.MARKET_TICKERS, years=years)
        got = len(set(tickers) & set(prices.close.columns))
        log.info("got prices for %d of %d tickers", got, len(tickers))
        if got < 0.6 * len(tickers):
            raise RuntimeError(
                f"Yahoo Finance only returned {got} of {len(tickers)} tickers. "
                "Stopping so a half-empty report is not published."
            )

    uni = uni.set_index("ticker")
    prices = drop_unfinished_day(prices, demo)
    close_all = prices.close
    stock_cols = [c for c in close_all.columns if c in uni.index]
    mkt_cols = [c for c in data.MARKET_TICKERS if c in close_all.columns]

    # drop days where almost nothing traded (holidays that slipped in), fill tiny gaps
    busy = close_all[stock_cols].notna().mean(axis=1) > 0.5
    close = close_all.loc[busy, stock_cols].ffill(limit=3)
    market = close_all.loc[busy, mkt_cols].ffill(limit=3)
    close_split = prices.close_split.loc[busy, stock_cols].ffill(limit=3)
    volume = prices.volume.loc[busy, stock_cols].ffill(limit=3)
    splits = prices.splits.loc[busy].reindex(columns=stock_cols).fillna(0.0)
    as_of = close.index[-1]
    spy = market["SPY"] if "SPY" in market else None

    fund = None
    if use_fundamentals:
        dates = model.sample_dates(close.index)
        if demo:
            sec_data, yahoo, cik_of = fundamentals.demo_sources(close, stock_cols)
        else:
            cik_of = {t: c for t, c in uni.get("cik", pd.Series(dtype=float)).items() if pd.notna(c)}
            missing = [t for t in stock_cols if t not in cik_of]
            if missing:
                try:
                    lookup = sec.ticker_map()
                    cik_of.update({t: lookup[t] for t in missing if t in lookup})
                except Exception as exc:
                    log.warning("SEC ticker list failed: %s", exc)
            sec_data = sec.load_all([cik_of[t] for t in stock_cols if t in cik_of], cache_dir,
                                    start=str(close.index[0].date()))
            yahoo = data.yahoo_earnings(stock_cols, cache_dir)
        if spy is None:
            spy_like = np.exp(np.log(close).diff().mean(axis=1).fillna(0).cumsum())
        else:
            spy_like = spy
        fund = fundamentals.build(dates, stock_cols, close, close_split, volume, splits,
                                  spy_like, cik_of, sec_data, yahoo)
        log.info("fundamentals: filings for %d of %d stocks, analyst surprises for %d",
                 fund.coverage["sec_companies"], len(stock_cols), fund.coverage["yahoo_surprise"])

    # one model per horizon: 1, 2 and 3 months ahead
    results = {}
    for suffix, horizon in model.HORIZONS.items():
        panel = model.build_panel(
            close, volume, uni["sector"], spy,
            extra=fund.features if fund else None, sector_neutral=fundamentals.SECTOR_NEUTRAL,
            horizon=horizon,
        )
        name = model.HORIZON_NAME[suffix]
        log.info("%s: testing the model on history (%d inputs) ...", name, len(panel.features))
        bt_h = model.walk_forward(panel, top_n=top_n)
        log.info("%s back-test: rank correlation %.3f over %d periods",
                 name, bt_h.summary["ic_mean"], bt_h.summary["months"])
        bt_price_h = None
        if len(panel.features) > len(model.PRICE_FEATURES):
            bt_price_h = model.walk_forward(panel, top_n=top_n, features=model.PRICE_FEATURES)
            log.info("%s back-test, prices only: rank correlation %.3f", name, bt_price_h.summary["ic_mean"])
        results[suffix] = {
            "bt": bt_h, "bt_price": bt_price_h, "signals": model.signal_table(panel, bt_h),
            "preds": model.forecast_latest(panel, bt_h),
        }
    bt, bt_price, signals = results[""]["bt"], results[""]["bt_price"], results[""]["signals"]
    preds = results[""]["preds"]
    for suffix in ("_2m", "_3m"):
        longer = results[suffix]["preds"][
            ["exp_price", "low", "high", "exp_return", "vs_market", "p_up", "score", "rank", "why"]]
        preds = preds.join(longer.add_suffix(suffix))
    preds.insert(0, "name", uni["name"].reindex(preds.index))
    preds.insert(1, "sector", uni["sector"].reindex(preds.index))
    if fund is not None:
        preds = preds.join(fund.last)
        preds["next_earnings"] = pd.Series(fund.next_earnings).reindex(preds.index)

    picks = list(preds.head(top_n).index) + list(preds.tail(top_n).index)
    picks += [t for t in extra_tickers if t in preds.index and t not in picks]
    extra = data.enrich(picks) if (enrich and not demo) else {}

    scorecards = [sc for sc in (live_scorecard(out_dir, close, top_n=top_n, suffix=sfx)
                                for sfx in model.HORIZONS) if sc]
    meta = {"as_of": as_of, "universe_label": label, "universe_source": source, "demo": demo,
            "coverage": fund.coverage if fund else None}
    md = report.build_markdown(preds, bt, extra, market_backdrop(market, demo),
                               scorecards, meta, top_n=top_n, bt_price=bt_price, signals=signals,
                               horizons=results)
    paths = report.write_outputs(out_dir, md, preds, extra, as_of)
    log.info("report written to %s", paths["report"])
    return {"preds": preds, "backtest": bt, "backtest_price": bt_price, "signals": signals,
            "horizons": results,
            "paths": paths, "as_of": as_of, "extra": extra, "fundamentals": fund}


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
        ]
        for sfx in ("_2m", "_3m"):
            if f"exp_price{sfx}" in df.columns and pd.notna(r.get(f"exp_price{sfx}")):
                lines.append(
                    f"  Expected in {model.HORIZON_NAME[sfx]}:{' ' * (9 - len(model.HORIZON_NAME[sfx]))}"
                    f"{report.money(r[f'exp_price{sfx}'])} ({report.pct(r[f'exp_return{sfx}'])}), "
                    f"range {report.money(r[f'low{sfx}'])} to {report.money(r[f'high{sfx}'])}, "
                    f"chance up {report.pct(r[f'p_up{sfx}'], 0, sign=False)}")
        lines += [
            f"  Why:                  {r['why']}",
        ]
        if "pe" in df.columns:
            lines.append(f"  Fundamentals:         {report.fund_line(r)}")
            lines.append(f"  Last earnings:        {report.earnings_line(r)}")
        lines.append("")
    lines.append(report.DISCLAIMER)
    return "\n".join(lines)

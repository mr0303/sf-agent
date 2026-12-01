"""Write the results as a Markdown report and CSV files."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from .model import HORIZON, Backtest, verdict

DISCLAIMER = (
    "This is a statistical estimate from past prices. It is not financial advice "
    "and it will often be wrong. Do your own checks before trading."
)


def pct(x, digits: int = 1, sign: bool = True) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    v = round(x * 100, digits) + 0.0  # "+ 0.0" turns -0.0 into 0.0
    return f"{v:+.{digits}f}%" if sign else f"{v:.{digits}f}%"


def money(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"${x:,.2f}"


def _big(x) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    for unit, size in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if abs(x) >= size:
            return f"${x / size:.1f}{unit}"
    return f"${x:,.0f}"


def _cell(text) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def _table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _picks_table(df: pd.DataFrame, extra: dict, as_of: pd.Timestamp) -> str:
    horizon_end = as_of + pd.tseries.offsets.BDay(HORIZON)
    rows = []
    for t, r in df.iterrows():
        e = extra.get(t, {})
        target = e.get("analyst_target")
        analyst = (
            f"{money(target)} ({pct(target / r['price'] - 1, 0)})" if target else "n/a"
        )
        earn = e.get("earnings_date")
        flag = ""
        if earn and as_of <= pd.Timestamp(earn) <= horizon_end:
            flag = f" ⚠️ earnings {earn}"
        rows.append([
            int(r["rank"]), f"**{t}**", str(r["name"])[:28] + flag, r["sector"],
            money(r["price"]), f"{money(r['exp_price'])} ({pct(r['exp_return'])})",
            f"{money(r['low'])} to {money(r['high'])}", pct(r["p_up"], 0, sign=False),
            pct(r["vs_market"]), analyst,
        ])
    return _table(
        ["Rank", "Ticker", "Company", "Sector", "Price now", "Expected in 1 month",
         "Likely range (8 in 10)", "Chance up", "Vs average stock", "Analyst target (Yahoo)"],
        rows,
    )


def _details(df: pd.DataFrame, extra: dict) -> str:
    out = []
    for t, r in df.iterrows():
        e = extra.get(t, {})
        out.append(f"#### {t} — {r['name']}")
        out.append(f"- **Why the model picked it:** {r['why']}.")
        out.append(
            f"- **Price facts:** 12-month trend {pct(r['trend_12m'], 0)}, "
            f"last month {pct(r['move_1m'], 0)}, yearly volatility {pct(r['volatility'], 0, sign=False)}."
        )
        facts = []
        if e.get("market_cap"):
            facts.append(f"size {_big(e['market_cap'])}")
        if e.get("pe_forward"):
            facts.append(f"forward P/E {e['pe_forward']:.1f}")
        elif e.get("pe_trailing"):
            facts.append(f"P/E {e['pe_trailing']:.1f}")
        if e.get("rating"):
            n = e.get("n_analysts")
            facts.append(f"analysts say \"{str(e['rating']).replace('_', ' ')}\"" + (f" ({int(n)} analysts)" if n else ""))
        if e.get("earnings_date"):
            facts.append(f"next earnings {e['earnings_date']}")
        if facts:
            out.append(f"- **Yahoo Finance:** {', '.join(facts)}.")
        for item in e.get("news", []):
            src = " — ".join(x for x in (item.get("publisher"), item.get("date")) if x)
            out.append(f"- News: [{_cell(item['title'])}]({item['url']})" + (f" ({src})" if src else ""))
        out.append("")
    return "\n".join(out)


def _backtest_section(bt: Backtest) -> str:
    s = bt.summary
    n = s["top_n"]
    lines = [
        f"**Verdict: {verdict(s)}**",
        "",
        f"Test period: {s['start']:%b %Y} to {s['end']:%b %Y} ({s['months']} monthly forecasts). "
        "Each forecast used only data available at that time.",
        "",
        _table(
            ["Question", "Result", "What good looks like"],
            [
                ["Did higher-ranked stocks do better? (rank correlation)",
                 f"{s['ic_mean']:+.3f} (t-stat {s['ic_t']:.1f})", "Above +0.02, t-stat above 2"],
                ["Months where the ranking pointed the right way",
                 pct(s["ic_positive"], 0, sign=False), "Clearly above 50%"],
                [f"Top {n} picks vs the average stock, per month",
                 pct(s["top_vs_all"], 2), "Positive"],
                [f"Months the top {n} beat the average stock",
                 pct(s["top_win_rate"], 0, sign=False), "Clearly above 50%"],
                [f"Bottom {n} picks vs the average stock, per month",
                 pct(s["bottom_vs_all"], 2), "Negative"],
                ["Actual price landed inside the 'likely range'",
                 pct(s["range_hit"], 0, sign=False), "About 80%"],
            ],
        ),
        "",
        f"How the 'chance up' number held up (any stock went up in {pct(s['base_up'], 0, sign=False)} of months):",
        "",
        _table(
            ["Model said chance up was", "Number of forecasts", "Actually went up"],
            [[b["said"], f"{b['count']:,}",
              pct(b["went_up"], 0, sign=False) + (" (too few to judge)" if 0 < b["count"] < 200 else "")]
             for b in s["buckets"]],
        ),
        "",
        "By year:",
        "",
        _table(
            ["Year", "Months", "Rank correlation", f"Top {n} vs average", f"Bottom {n} vs average"],
            [[int(y), int(r["months"]), f"{r['ic']:+.3f}", pct(r["top_vs_all"], 2), pct(r["bottom_vs_all"], 2)]
             for y, r in bt.by_year.iterrows()],
        ),
    ]
    return "\n".join(lines)


def _scorecard_section(sc: dict | None) -> str:
    if not sc:
        return ("No live results yet. This fills in once forecasts are at least one "
                "month old. It compares what this agent said with what really happened.")
    return "\n".join([
        f"Based on {sc['snapshots']} past daily reports ({sc['first']} to {sc['last']}) "
        "that are now at least one month old.",
        "",
        _table(
            ["Question", "Live result"],
            [
                ["Did higher-ranked stocks do better? (rank correlation)", f"{sc['ic']:+.3f}"],
                [f"Top {sc['top_n']} picks vs the average stock", pct(sc["top_vs_all"], 2)],
                ["Actual price landed inside the 'likely range'", pct(sc["range_hit"], 0, sign=False)],
                ["Stocks given above 55% chance up that did go up", pct(sc["up_hit"], 0, sign=False)],
            ],
        ),
    ])


def build_markdown(
    preds: pd.DataFrame, bt: Backtest, extra: dict, backdrop: list[list[str]],
    scorecard: dict | None, meta: dict, top_n: int = 20,
) -> str:
    as_of = meta["as_of"]
    top, bottom = preds.head(top_n), preds.tail(top_n).iloc[::-1]
    demo = "> ⚠️ **DEMO RUN — the prices and companies below are made up. Not real data.**\n\n" if meta.get("demo") else ""
    parts = [
        f"# Stock agent — 1-month outlook, {meta['universe_label']}",
        "",
        demo + f"**Prices as of {as_of:%a %d %b %Y}** · {len(preds)} stocks scored · "
        f"report made {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC",
        "",
        f"> {DISCLAIMER}",
        "",
        "## How much to trust this",
        "",
        verdict(bt.summary) + " Details are in the back-test section below.",
        "",
    ]
    if backdrop:
        parts += ["## Market backdrop", "", _table(["Measure", "Latest", "Source"], backdrop), ""]
    parts += [
        f"## Top {len(top)}: the model expects these to do best",
        "",
        _picks_table(top, extra, as_of),
        "",
        f"## Bottom {len(bottom)}: the model expects these to do worst",
        "",
        _picks_table(bottom, extra, as_of),
        "",
        "## A closer look at the top 10",
        "",
        _details(top.head(10), extra),
        "## Back-test: how the model did on past data",
        "",
        _backtest_section(bt),
        "",
        "## Live scorecard: how past reports turned out",
        "",
        _scorecard_section(scorecard),
        "",
        "## How to read this",
        "",
        "- **Expected in 1 month**: the model's middle guess for the price about 21 trading days from now.",
        "- **Likely range (8 in 10)**: in the back-test, the real price landed in a range like this about 8 times out of 10. So 2 times in 10 it lands outside.",
        "- **Chance up**: how often stocks with a similar forecast went up in the back-test.",
        "- **Vs average stock**: how much better or worse than the average stock in the list the model expects.",
        "- **Analyst target**: Wall Street's average 12-month price target from Yahoo Finance. It is a cross-check, not part of the model.",
        "- ⚠️ **earnings**: the company reports results inside the next month. Expect a bigger move than usual, either way.",
        "",
        "## Limits you should know",
        "",
        "- The model only looks at price and volume history. It does not read news, earnings or the economy. Those are shown next to the picks so you can judge them yourself.",
        "- The back-test uses today's list of companies for past years. Companies that dropped out of the index are missing. This makes past results look a bit better than they really were.",
        "- The back-test ignores trading costs and taxes.",
        "- One month is short. Most of any stock's 1-month move is noise that no model can predict.",
        "",
        "## Data sources",
        "",
        f"- Prices, volumes, analyst targets, company facts, news: Yahoo Finance.",
        f"- Stock list: {meta['universe_source']}.",
        "- Interest rates: FRED (Federal Reserve Bank of St. Louis).",
        "",
        f"The full list of all {len(preds)} stocks is in `latest.csv` in this folder.",
        "",
    ]
    return "\n".join(parts)


def write_outputs(out_dir: Path, markdown: str, preds: pd.DataFrame, extra: dict, as_of) -> dict:
    out_dir = Path(out_dir)
    (out_dir / "history").mkdir(parents=True, exist_ok=True)
    table = preds.copy()
    table.insert(0, "as_of", pd.Timestamp(as_of).date().isoformat())
    for key in ("analyst_target", "rating", "n_analysts", "pe_forward", "earnings_date"):
        table[key] = [extra.get(t, {}).get(key, np.nan) for t in table.index]
    table = table.round(4)
    paths = {
        "report": out_dir / "latest.md",
        "csv": out_dir / "latest.csv",
        "history": out_dir / "history" / f"{pd.Timestamp(as_of):%Y-%m-%d}.csv",
    }
    paths["report"].write_text(markdown, encoding="utf-8")
    table.to_csv(paths["csv"], index_label="ticker")
    table[["as_of", "price", "exp_price", "low", "high", "p_up", "score", "rank"]].to_csv(
        paths["history"], index_label="ticker"
    )
    return paths

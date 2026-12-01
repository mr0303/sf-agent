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
        earn = e.get("earnings_date") or (r.get("next_earnings") if isinstance(r.get("next_earnings"), str) else None)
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


def _num(x, fmt="{:.1f}") -> str:
    return "n/a" if x is None or pd.isna(x) else fmt.format(x)


def fund_line(r) -> str:
    parts = []
    if pd.notna(r.get("pe")):
        parts.append(f"P/E {_num(r['pe'])}")
    elif pd.notna(r.get("ps")):
        parts.append("losing money (no P/E)")
    if pd.notna(r.get("ps")):
        parts.append(f"price/sales {_num(r['ps'])}")
    if pd.notna(r.get("rev_growth")):
        parts.append(f"sales {pct(r['rev_growth'], 0)} vs a year ago")
    if pd.notna(r.get("gross_margin")):
        parts.append(f"gross margin {pct(r['gross_margin'], 0, sign=False)}")
    if pd.notna(r.get("roe")):
        parts.append(f"return on equity {pct(r['roe'], 0, sign=False)}")
    return ", ".join(parts) if parts else "no filing data"


def earnings_line(r) -> str:
    parts = []
    when = r.get("last_earnings")
    if isinstance(when, str) and when:
        move = r.get("earnings_move")
        parts.append(f"{when}, stock moved {pct(move)} vs the market over 3 days"
                     if pd.notna(move) else when)
    sue = r.get("sue")
    if pd.notna(sue):
        word = ("well above" if sue > 1 else "a bit above" if sue > 0
                else "a bit below" if sue > -1 else "well below")
        parts.append(f"quarterly profit {word} a year ago")
    s = r.get("eps_surprise")
    if pd.notna(s):
        parts.append(f"{'beat' if s >= 0 else 'missed'} analyst EPS estimate by {abs(s) * 100:.0f}%")
    return "; ".join(parts) if parts else "no recent earnings data"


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
        if "pe" in df.columns:
            out.append(f"- **Fundamentals (SEC filings):** {fund_line(r)}.")
            out.append(f"- **Last earnings:** {earnings_line(r)}.")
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


def _compare_section(bt: Backtest, bt_price: Backtest | None) -> str:
    if bt_price is None:
        return ""
    a, b = bt_price.summary, bt.summary
    n = b["top_n"]
    rows = [
        ["Did higher-ranked stocks do better? (rank correlation)",
         f"{a['ic_mean']:+.3f} (t {a['ic_t']:.1f})", f"{b['ic_mean']:+.3f} (t {b['ic_t']:.1f})"],
        ["Months where the ranking pointed the right way",
         pct(a["ic_positive"], 0, sign=False), pct(b["ic_positive"], 0, sign=False)],
        [f"Top {n} vs the average stock, per month", pct(a["top_vs_all"], 2), pct(b["top_vs_all"], 2)],
        [f"Months the top {n} beat the average", pct(a["top_win_rate"], 0, sign=False),
         pct(b["top_win_rate"], 0, sign=False)],
        [f"Bottom {n} vs the average stock, per month", pct(a["bottom_vs_all"], 2), pct(b["bottom_vs_all"], 2)],
        ["Price landed inside the 'likely range'", pct(a["range_hit"], 0, sign=False),
         pct(b["range_hit"], 0, sign=False)],
    ]
    better = b["ic_mean"] - a["ic_mean"]
    if better > 0.01 and b["ic_t"] > a["ic_t"]:
        note = "Adding fundamentals and earnings data **helped** in the back-test."
    elif better < -0.01:
        note = "Adding fundamentals and earnings data **made the back-test worse**."
    else:
        note = "Adding fundamentals and earnings data made **little difference** in the back-test."
    return "\n".join([
        "### Prices only vs prices + fundamentals + earnings",
        "",
        note + " Both versions were tested on the same months, the same way.",
        "",
        _table(["Question", "Prices only", "With fundamentals + earnings"], rows),
        "",
    ])


def _signals_section(signals: pd.DataFrame | None) -> str:
    if signals is None or signals.empty:
        return ""
    order = {"Price": 0, "Fundamentals": 1, "Earnings": 2}
    sig = signals.assign(o=signals["group"].map(order).fillna(3), a=-signals["t"].abs().fillna(0))
    rows = []
    for f, r in sig.sort_values(["o", "a"]).iterrows():
        t = r["t"]
        if pd.notna(t) and t >= 2 and r["ic"] > 0:
            word = "Higher was better"
        elif pd.notna(t) and t <= -2 and r["ic"] < 0:
            word = "Higher was worse"
        else:
            word = "No clear link"
        rows.append([r["group"], r["label"], f"{r['ic']:+.3f}" if pd.notna(r["ic"]) else "n/a",
                     f"{t:.1f}" if pd.notna(t) else "n/a", word,
                     pct(r["coverage"], 0, sign=False)])
    return "\n".join([
        "### Which inputs mattered on their own",
        "",
        "Each input tested alone over the same months. A rank correlation near 0 means it told us "
        "nothing about next month. A t-stat beyond ±2 means the link was steady, not luck.",
        "",
        _table(["Type", "Input", "Rank correlation", "t-stat", "Verdict", "Data coverage"], rows),
        "",
    ])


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


def _coverage_line(cov: dict | None) -> str:
    if not cov:
        return ""
    return (f"Data found: SEC filings for {cov['sec_companies']} of {cov['tickers']} stocks, "
            f"analyst EPS estimates for {cov['yahoo_surprise']}.\n")


def build_markdown(
    preds: pd.DataFrame, bt: Backtest, extra: dict, backdrop: list[list[str]],
    scorecard: dict | None, meta: dict, top_n: int = 20,
    bt_price: Backtest | None = None, signals: pd.DataFrame | None = None,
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
    if bt_price is not None:
        parts[-1:-1] = ["",
            f"Back-test rank correlation: {bt_price.summary['ic_mean']:+.3f} with prices only, "
            f"{bt.summary['ic_mean']:+.3f} with fundamentals and earnings added "
            "(0 = no skill, +0.05 = good for this kind of model)."]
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
        _compare_section(bt, bt_price),
        "### Details for the model used today" if bt_price is not None else "",
        "",
        _backtest_section(bt),
        "",
        _signals_section(signals),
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
        "- The model uses price history, company filings and earnings results. It does not read news or the economy. News is shown next to the picks so you can judge it yourself.",
        "- Financial numbers are used only from the day after they were filed with the SEC, so the back-test does not peek at the future.",
        "- The back-test uses today's list of companies for past years. Companies that dropped out of the index are missing. This makes past results look a bit better than they really were.",
        "- The back-test ignores trading costs and taxes.",
        "- One month is short. Most of any stock's 1-month move is noise that no model can predict.",
        "",
        "## Data sources",
        "",
        "- Prices, volumes, analyst targets and ratings, EPS estimates vs actuals, news: Yahoo Finance.",
        "- Sales, profit, cash flow, assets, equity, share counts, earnings release dates: SEC EDGAR filings (10-Q, 10-K, 8-K).",
        f"- Stock list: {meta['universe_source']}.",
        "- Interest rates: FRED (Federal Reserve Bank of St. Louis).",
        "",
        _coverage_line(meta.get("coverage")),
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

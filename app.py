"""Ask-a-stock app.

Run on your computer:   streamlit run app.py
Or host it for free on Streamlit Community Cloud (see README).

Type a question like "How will Nvidia do over the next 2 weeks?".
The app shows the stock's real price for that past period, then the
model's forecast for the same period ahead, with a likely range.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import importlib

import stock_agent.app_logic
import stock_agent.data
import stock_agent.guard
import stock_agent.model
import stock_agent.report


def _reload_if_changed() -> None:
    """Streamlit keeps imported modules in memory when the code is updated.
    If any of our files changed, reload them all (in order), so new and old
    code are never mixed."""
    mods = [stock_agent.model, stock_agent.data, stock_agent.report, stock_agent.app_logic,
            stock_agent.guard]
    stamps = [Path(m.__file__).stat().st_mtime for m in mods]
    if any(getattr(m, "_file_mtime", None) != t for m, t in zip(mods, stamps)):
        for m, t in zip(mods, stamps):
            importlib.reload(m)
            m._file_mtime = t


_reload_if_changed()

from stock_agent import app_logic as al  # noqa: E402
from stock_agent import guard as ai_guard  # noqa: E402
from stock_agent.report import DISCLAIMER, earnings_line, fund_line, money, pct  # noqa: E402

ROOT = Path(__file__).parent
REPORTS = Path(os.environ.get("STOCK_APP_REPORTS", ROOT / "reports"))
DEMO = os.environ.get("STOCK_APP_DEMO") == "1"
MAX_STOCKS = 3
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#64748b"
OTHER_NAMES = {"SPY": "S&P 500 index fund", "QQQ": "Nasdaq-100 index fund", "^VIX": "Fear gauge (VIX)"}

st.set_page_config(page_title="Ask about a stock", page_icon="📈", layout="centered")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@st.cache_data(ttl=600, show_spinner=False)
def load_forecast(path: str, mtime: float):
    df = pd.read_csv(path, index_col="ticker")
    return df, pd.Timestamp(df["as_of"].iloc[0])


@st.cache_data(ttl=600, show_spinner=False)
def load_trust(path: str, mtime: float) -> str:
    text = Path(path).read_text(encoding="utf-8")
    if "## How much to trust this" not in text:
        return ""
    part = text.split("## How much to trust this", 1)[1].split("\n## ", 1)[0]
    lines = [line.strip() for line in part.strip().splitlines() if line.strip()]
    lines = [l for l in lines if l.startswith("- ")] or lines  # keep the per-horizon list if there is one
    text = "\n".join(lines).replace(" Details are in the back-test section below.", "")
    return text.replace("Better than a coin flip, far from certain.", "").replace("  ", " ")


@st.cache_data(ttl=900, show_spinner=False)
def history(ticker: str) -> pd.Series | None:
    """About 3 months of daily closing prices."""
    if DEMO:
        from stock_agent.data import demo_prices
        close, _, _ = demo_prices()
        return close[ticker].tail(260) if ticker in close.columns else None
    try:
        import yfinance as yf
        h = yf.Ticker(ticker).history(period="1y", auto_adjust=True)
    except Exception:
        return None
    if h is None or h.empty or "Close" not in h:
        return None
    s = h["Close"].dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")]


@st.cache_data(ttl=1800, show_spinner=False)
def news(ticker: str) -> list[dict]:
    if DEMO:
        return []
    try:
        import yfinance as yf
        from stock_agent.data import _news
        return _news(yf.Ticker(ticker).news, limit=3)
    except Exception:
        return []


def setting(name: str) -> str | None:
    """A setting from Streamlit secrets, or else from the environment."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name)


@st.cache_resource(show_spinner=False)
def get_guard(key_hint: str, code_version: float):
    return ai_guard.from_settings(setting)


@st.cache_data(ttl=900, show_spinner=False)
def guard_status(key_hint: str, code_version: float) -> tuple[bool, str | None]:
    """Quick test call so the sidebar can say whether AI Defense is working."""
    g = get_guard(key_hint, code_version)
    if g is None:
        return False, None
    v = g.check("What is the price of AAPL?")
    return v.checked, v.error


GUARD_KEY = (setting("AI_DEFENSE_API_KEY") or "")[-4:]  # changes when the key changes
GUARD_CODE = Path(ai_guard.__file__).stat().st_mtime     # changes when guard.py is updated
guard = get_guard(GUARD_KEY, GUARD_CODE)

csv_path = REPORTS / "latest.csv"
if csv_path.exists():
    forecast, as_of = load_forecast(str(csv_path), csv_path.stat().st_mtime)
else:
    forecast, as_of = pd.DataFrame(columns=["name"]), None
md_path = REPORTS / "latest.md"
trust = load_trust(str(md_path), md_path.stat().st_mtime) if md_path.exists() else ""


# --------------------------------------------------------------------------
# Chart and answer for one stock
# --------------------------------------------------------------------------
def chart(t: str, hist: pd.Series | None, path: al.Path, start_day: pd.Timestamp,
          label: str, days: int, has_model: bool) -> go.Figure:
    fig = go.Figure()
    color = ORANGE if has_model else GREY
    fig.add_trace(go.Scatter(
        x=list(path.dates) + list(path.dates[::-1]), y=list(path.high) + list(path.low[::-1]),
        fill="toself", fillcolor="rgba(234,88,12,0.15)" if has_model else "rgba(100,116,139,0.15)",
        line=dict(width=0), hoverinfo="skip", name="Likely range (8 in 10)"))
    fig.add_trace(go.Scatter(
        x=path.dates, y=path.mid, mode="lines", line=dict(color=color, width=2, dash="dash"),
        name="Forecast" if has_model else "No direction (no model forecast)",
        hovertemplate="%{x|%d %b}<br>Forecast $%{y:,.2f}<extra></extra>"))
    if hist is not None and len(hist):
        past = hist[hist.index <= start_day].tail(days + 1)
        after = hist[hist.index >= start_day]
        fig.add_trace(go.Scatter(
            x=past.index, y=past.values, mode="lines", line=dict(color=BLUE, width=2.5),
            name=f"Actual, past {label}", hovertemplate="%{x|%d %b}<br>$%{y:,.2f}<extra></extra>"))
        if len(after) > 1:
            fig.add_trace(go.Scatter(
                x=after.index, y=after.values, mode="lines+markers", line=dict(color=BLUE, width=2.5),
                marker=dict(size=5), name="Actual, since the forecast",
                hovertemplate="%{x|%d %b}<br>$%{y:,.2f}<extra></extra>"))
    fig.add_vline(x=start_day, line=dict(color=GREY, width=1, dash="dot"))
    fig.add_annotation(x=start_day, y=1, yref="paper", text="Forecast starts", showarrow=False,
                       xanchor="left", yanchor="bottom", font=dict(size=11, color=GREY))
    end = path.dates[-1]
    for y, txt in ((path.high[-1], f"${path.high[-1]:,.2f}"), (path.mid[-1], f"<b>${path.mid[-1]:,.2f}</b>"),
                   (path.low[-1], f"${path.low[-1]:,.2f}")):
        fig.add_annotation(x=end, y=y, text=txt, showarrow=False, xanchor="left", xshift=4,
                           font=dict(size=11, color=color))
    fig.update_layout(
        height=380, margin=dict(l=10, r=70, t=30, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
        yaxis=dict(title=None, tickprefix="$", separatethousands=True), xaxis=dict(title=None),
    )
    return fig


def answer_stock(t: str, label: str, key: str) -> None:
    days = al.WINDOWS[label]
    row = forecast.loc[t] if t in forecast.index else None
    hist = history(t)
    if row is None and (hist is None or len(hist) < 30):
        st.warning(f"I couldn't find **{t}**. Check the ticker, or try the company name.")
        return
    name = row["name"] if row is not None and isinstance(row.get("name"), str) else OTHER_NAMES.get(t, t)
    st.subheader(f"{name} ({t})")

    if row is not None:
        path = al.forecast_path(row, as_of, days)
        start_day = as_of
    else:
        path = al.volatility_path(hist, days)
        start_day = hist.index[-1]
        st.info("This stock is not in today's forecast list (the model covers the S&P 500). "
                "The chart shows its real price and a range based only on how much it usually moves. "
                "To add it to the daily forecast, run the agent with `--extra " + t + "`.")

    now = float(hist.iloc[-1]) if hist is not None and len(hist) else float(row["price"])
    past = al.past_change(hist, days) if hist is not None else None
    spy = history("SPY")
    spy_past = al.past_change(spy, days) if spy is not None else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Price now", money(now))
    c2.metric(f"Past {label}", pct(past), help=f"S&P 500 over the same time: {pct(spy_past)}"
              if spy_past is not None else None,
              delta=f"{pct(past - spy_past)} vs S&P 500" if past is not None and spy_past is not None else None)
    if row is not None:
        c3.metric(f"Expected in {label}", money(path.mid[-1]), delta=pct(path.exp_return))
        c4.metric("Chance it goes up", pct(path.p_up, 0, sign=False))
    else:
        c3.metric(f"Range in {label}", f"{money(path.low[-1])}–{money(path.high[-1])}")
        c4.metric("Chance it goes up", "n/a")

    st.plotly_chart(chart(t, hist, path, start_day, label, days, row is not None),
                    width="stretch", key=f"chart_{key}_{t}")

    if row is None:
        return
    if path.from_model:
        approx = ""
    elif days < al.WINDOWS["1 month"]:
        approx = " Periods under a month are scaled from the 1-month forecast, so treat them as rough."
    else:
        approx = " This length sits between the model's 1, 2 and 3 month forecasts, so it is filled in between them."
    st.caption(f"8 in 10 times in the back-test, the price ended inside the shaded range "
               f"({money(path.low[-1])} to {money(path.high[-1])}).{approx} "
               f"Forecast made from the close on {as_of:%a %d %b %Y}.")
    with st.expander("Why, and key facts"):
        lines = [f"- **Rank:** {int(row['rank'])} of {len(forecast)} stocks for 1 month"
                 + (f", {int(row['rank_3m'])} for 3 months" if pd.notna(row.get("rank_3m", np.nan)) else ""),
                 f"- **Why the model thinks so (1 month):** {row['why']}"]
        if isinstance(row.get("why_3m"), str) and row.get("why_3m") != row["why"]:
            lines.append(f"- **Why (3 months):** {row['why_3m']}")
        if "pe" in row.index:
            lines.append(f"- **Fundamentals (SEC filings):** {fund_line(row)}")
            lines.append(f"- **Last earnings:** {earnings_line(row)}")
        nxt = row.get("next_earnings") if isinstance(row.get("next_earnings"), str) else row.get("earnings_date")
        if isinstance(nxt, str) and nxt:
            lines.append(f"- **Next earnings:** {nxt}. Expect a bigger move than usual around that day.")
        if pd.notna(row.get("analyst_target", np.nan)):
            lines.append(f"- **Analyst 12-month target (Yahoo):** {money(row['analyst_target'])}"
                         + (f", rating \"{str(row['rating']).replace('_', ' ')}\"" if isinstance(row.get("rating"), str) else ""))
        st.markdown("\n".join(lines))
        horizon_rows = []
        for sfx, name in (("", "1 month"), ("_2m", "2 months"), ("_3m", "3 months")):
            if pd.notna(row.get(f"exp_price{sfx}", np.nan)):
                horizon_rows.append({
                    "Forecast": name, "Expected": money(row[f"exp_price{sfx}"]),
                    "Change": pct(row[f"exp_return{sfx}"]),
                    "Likely range": f"{money(row[f'low{sfx}'])} to {money(row[f'high{sfx}'])}",
                    "Chance up": pct(row[f"p_up{sfx}"], 0, sign=False)})
        if len(horizon_rows) > 1:
            st.markdown("**The model's forecasts by length**")
            st.dataframe(pd.DataFrame(horizon_rows), hide_index=True, width="stretch")
        items = news(t)
        if items:
            st.markdown("**Latest news (Yahoo Finance)**\n" + "\n".join(
                f"- [{i['title']}]({i['url']}) — {i['publisher']} {i['date']}" for i in items))


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
first_visit = "msgs" not in st.session_state
if first_visit:
    st.session_state.msgs = []
    st.session_state.next_id = 0

def ask(text: str, inspect: bool = True) -> None:
    """inspect: send the question to Cisco AI Defense first (off for the app's own buttons)."""
    notice, check_line = None, None
    if inspect and guard is not None:
        with st.spinner("Checking your question with Cisco AI Defense..."):
            verdict = guard.check(text)
        check_line = verdict.summary()
        if verdict.checked and not verdict.safe:
            shown = "(question hidden: it contained personal data)" if verdict.privacy else text
            st.session_state.msgs.append({"role": "user", "text": shown})
            st.session_state.msgs.append({"role": "assistant", "id": st.session_state.next_id,
                                          "blocked": verdict.message(), "event_id": verdict.event_id,
                                          "severity": verdict.severity, "check": check_line})
            st.session_state.next_id += 1
            return
        if not verdict.checked:
            notice = (f"Cisco AI Defense could not check this question ({verdict.error}), "
                      "so it was answered without the check.")
        elif verdict.flagged:
            notice = verdict.note()
    q = al.parse_question(text, forecast)
    st.session_state.msgs.append({"role": "user", "text": text})
    st.session_state.msgs.append({
        "notice": notice, "check": check_line,
        "role": "assistant", "id": st.session_state.next_id,
        "tickers": (q.tickers + q.unknown)[:MAX_STOCKS], "unknown": [],
        "window": q.window,
    })
    st.session_state.next_id += 1


def _ask_example() -> None:
    if st.session_state.get("example"):
        ask(st.session_state.example, inspect=False)
    st.session_state.example = None


with st.sidebar:
    st.header("📈 Stock agent")
    if as_of is not None:
        st.write(f"Forecast from prices as of **{as_of:%a %d %b %Y}**, {len(forecast)} stocks.")
    else:
        st.warning("No forecast file found yet. Run `python -m stock_agent run` first, "
                   "or wait for the daily run.")
    default_window = st.segmented_control("Default time", list(al.WINDOWS), default=al.DEFAULT_WINDOW,
                                          format_func=al.SHORT.get, required=True, key="default_window")
    if trust:
        st.markdown("**How much to trust it** (back-test)")
        st.caption(trust)
    if len(forecast):
        st.markdown("**Today's top 5**")
        for t, r in forecast.sort_values("rank").head(5).iterrows():
            st.button(f"{t} · {pct(r['exp_return'])} in 1 month", key=f"top_{t}", width="stretch",
                      on_click=ask, args=(t, False))
    st.markdown("**Safety check**")
    if guard is None:
        st.caption("Cisco AI Defense is off (no API key set).")
    else:
        ok, err = guard_status(GUARD_KEY, GUARD_CODE)
        if ok:
            st.caption(f"🛡️ Questions are checked by Cisco AI Defense ({guard.where}), "
                       f"using {guard.mode}.")
            if guard.skipped:
                st.caption("Rules your AI Defense doesn't support were skipped: " + ", ".join(guard.skipped))
        else:
            st.caption(f"⚠️ Cisco AI Defense is set up but not answering ({err}). "
                       "Questions are answered without the check.")
    show_checks = st.toggle("Show AI Defense result under each answer", value=True,
                            disabled=guard is None, key="show_checks") if guard is not None else False
    if st.session_state.msgs:
        st.button("Clear chat", width="stretch", on_click=lambda: st.session_state.update(msgs=[]))


st.title("Ask about a stock")
if first_visit and st.query_params.get("q"):  # a question in the link, e.g. ?q=NVDA+2+weeks
    ask(st.query_params["q"])
prompt = st.chat_input("e.g. How will Nvidia do over the next 2 weeks?")
if prompt:
    ask(prompt)

if not st.session_state.msgs:
    st.write("Type a ticker or company name, and optionally a time (1 week to 3 months). "
             "You'll get the real price for that past period and the forecast for the same period ahead.")
    examples = ["How will Nvidia do over the next 2 weeks?", "AAPL next quarter", "Compare Google and Microsoft, 1 month"]
    st.pills("Try one", examples, key="example", on_change=_ask_example)

for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.write(m["text"])
            continue
        if m.get("blocked"):
            st.error("🛡️ " + m["blocked"])
            if show_checks and m.get("check"):
                st.caption("🛡️ " + m["check"])
            continue
        if m.get("notice"):
            st.caption("⚠️ " + m["notice"])
        if show_checks and m.get("check") and not m.get("notice"):
            st.caption("🛡️ " + m["check"])
        stocks = m["tickers"] or m["unknown"]
        if not stocks:
            st.write("I couldn't tell which stock you mean. Try a ticker (like **NVDA**) "
                     "or a company name (like **Nvidia**).")
            continue
        label = st.segmented_control("Time", list(al.WINDOWS), default=m["window"] or default_window,
                                     format_func=al.SHORT.get, required=True, key=f"win_{m['id']}")
        for t in stocks:
            answer_stock(t, label, str(m["id"]))

st.caption(DISCLAIMER)

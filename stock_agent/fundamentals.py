"""Turn filings and earnings data into model inputs, point in time.

The rule everywhere: a number is used only from the business day AFTER it
was filed or announced. So the back-test never sees anything early.

Signals made here
-----------------
Value (cheap or expensive vs ...):  profits (ey), book value (bm),
                                     sales (sp), operating cash flow (cfp)
Quality:  return on equity (roe), gross profit / assets (gpa),
          accruals = profit not backed by cash
Growth:   sales growth (rev_g), asset growth (asset_g)
Earnings: profit change vs the same quarter last year (sue),
          stock move around the last earnings release (ear),
          beat or miss vs analyst EPS estimate (eps_surprise, from Yahoo)

Value and quality are compared within each sector (a bank is compared
with banks, not with software companies).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FUND_FEATURES = ["ey", "bm", "sp", "cfp", "roe", "gpa", "rev_g", "asset_g", "accruals", "sue"]
EARN_FEATURES = ["ear", "eps_surprise"]
ALL_FEATURES = FUND_FEATURES + EARN_FEATURES
SECTOR_NEUTRAL = {"ey", "bm", "sp", "cfp", "roe", "gpa", "rev_g", "asset_g", "accruals"}

# Berkshire reports its share count in Class A equivalents; BRK-B is 1/1500 of one.
SHARE_BASIS = {"BRK-B": 1500.0}
STALE = pd.Timedelta(days=200)        # ignore financials older than this
EARN_WINDOW = pd.Timedelta(days=100)  # earnings news counts for about a quarter
TURNOVER_OK = (1e-4, 0.10)            # daily trading / market value, sanity range


def next_bday(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s).to_numpy().astype("datetime64[D]")
    ok = ~np.isnat(d)
    out = np.full(len(d), np.datetime64("NaT", "D"), dtype="datetime64[D]")
    out[ok] = np.busday_offset(d[ok], 1, roll="forward")
    return pd.Series(out.astype("datetime64[ns]"), index=s.index)


# --------------------------------------------------------------------------
# One company: quarterly values from mixed 3/6/9/12-month figures
# --------------------------------------------------------------------------
def quarterly(f: pd.DataFrame) -> pd.DataFrame:
    """f: start, end, val, filed for one item of one company.

    Companies report 3-month figures in each 10-Q, but cash flow only
    year-to-date, and the 4th quarter only inside the full-year 10-K.
    A missing quarter is the difference of two figures that start on the
    same day (for example 12 months minus 9 months).
    """
    f = f.dropna(subset=["start", "end"])
    if f.empty:
        return pd.DataFrame(columns=["end", "q", "filed"])
    st = f["start"].to_numpy().astype("datetime64[D]")
    en = f["end"].to_numpy().astype("datetime64[D]")
    val = f["val"].to_numpy(dtype=float)
    fd = f["filed"].to_numpy().astype("datetime64[ns]")
    dur = (en - st).astype(int)
    order = np.argsort(fd, kind="stable")  # earliest filing first
    q: dict = {}
    groups: dict = {}
    for i in order:
        d = dur[i]
        if 80 <= d <= 100:
            q.setdefault(en[i], (val[i], fd[i]))
        if 80 <= d <= 380:
            groups.setdefault(st[i], {}).setdefault(en[i], (val[i], fd[i]))
    for g in groups.values():
        if len(g) < 2:
            continue
        ends = sorted(g)
        for a, b in zip(ends, ends[1:]):
            if 80 <= int((b - a).astype(int)) <= 100 and b not in q:
                q[b] = (g[b][0] - g[a][0], max(g[a][1], g[b][1]))
    # 4th quarter = full year minus the three quarters inside it
    for i in order:
        if 350 <= dur[i] <= 380 and en[i] not in q:
            inside = [e for e in q if st[i] + np.timedelta64(80, "D") <= e <= en[i] - np.timedelta64(80, "D")]
            if len(inside) == 3:
                q[en[i]] = (val[i] - sum(q[e][0] for e in inside),
                            max([fd[i]] + [q[e][1] for e in inside]))
    if not q:
        return pd.DataFrame(columns=["end", "q", "filed"])
    ends = sorted(q)
    return pd.DataFrame({
        "end": np.array(ends, dtype="datetime64[D]").astype("datetime64[ns]"),
        "q": [q[e][0] for e in ends],
        "filed": np.array([q[e][1] for e in ends], dtype="datetime64[ns]"),
    })


def _year_ago(ends: pd.Series) -> np.ndarray:
    """Position of the row about one year earlier, or -1."""
    e = ends.to_numpy().astype("datetime64[ns]")
    lo = np.searchsorted(e, e - np.timedelta64(380, "D"), side="left")
    hi = np.searchsorted(e, e - np.timedelta64(350, "D"), side="right")
    return np.where(hi > lo, hi - 1, -1)


def flow_table(q: pd.DataFrame) -> pd.DataFrame:
    """Add trailing-12-month totals, yearly growth and profit surprise."""
    q = q.sort_values("end").reset_index(drop=True)
    n = len(q)
    ends = q["end"].to_numpy().astype("datetime64[D]")
    vals = q["q"].to_numpy(dtype=float)
    filed = q["filed"].to_numpy().astype("datetime64[ns]").copy()
    ttm = np.full(n, np.nan)
    if n >= 4:
        span = (ends[3:] - ends[:-3]).astype(int)
        ok = (span >= 250) & (span <= 290)
        sums = vals[3:] + vals[2:-1] + vals[1:-2] + vals[:-3]
        latest = np.maximum.reduce([filed[3:], filed[2:-1], filed[1:-2], filed[:-3]])
        ttm[3:] = np.where(ok, sums, np.nan)
        filed[3:] = np.where(ok, latest, filed[3:])
    q = q.assign(ttm=ttm, filed=filed)
    j = _year_ago(q["end"])
    has = j >= 0
    jj = np.maximum(j, 0)
    prev_ttm = np.where(has, ttm[jj], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        q["growth"] = np.where(prev_ttm > 0, ttm / prev_ttm - 1, np.nan)
    diff = pd.Series(np.where(has, vals - vals[jj], np.nan))
    spread = diff.rolling(8, min_periods=4).std()
    q["sue"] = (diff / spread.replace(0, np.nan)).to_numpy()
    return q


def level_table(f: pd.DataFrame) -> pd.DataFrame:
    """Balance-sheet items: one value per date, plus yearly growth."""
    f = f.sort_values(["end", "filed"]).drop_duplicates("end").reset_index(drop=True)
    t = f[["end", "val", "filed"]].copy()
    j = _year_ago(t["end"])
    prev = np.where(j >= 0, t["val"].to_numpy()[np.maximum(j, 0)], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t["growth"] = np.where(prev > 0, t["val"] / prev - 1, np.nan)
    return t


def share_table(f: pd.DataFrame) -> pd.DataFrame:
    if f.empty:
        return pd.DataFrame(columns=["end", "val", "filed"])
    best = f[f["prio"] == f["prio"].min()].copy()
    best["dur"] = (best["end"] - best["start"]).dt.days.fillna(0)
    best = best.sort_values(["end", "dur", "filed"]).drop_duplicates("end")
    return best[["end", "val", "filed"]].reset_index(drop=True)


def company_tables(facts: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if facts is None or facts.empty:
        return {}
    by = {c: g for c, g in facts.groupby("concept")}
    out = {}
    for c in ("rev", "ni", "ocf"):
        if c in by:
            out[c] = flow_table(quarterly(by[c]))
    gp = quarterly(by["gp"]) if "gp" in by else pd.DataFrame(columns=["end", "q", "filed"])
    if "rev" in by and "cogs" in by:  # gross profit = sales - cost of sales, where missing
        alt = quarterly(by["rev"]).merge(quarterly(by["cogs"]), on="end", suffixes=("_r", "_c"))
        alt = pd.DataFrame({"end": alt["end"], "q": alt["q_r"] - alt["q_c"],
                            "filed": alt[["filed_r", "filed_c"]].max(axis=1)})
        gp = pd.concat([gp, alt[~alt["end"].isin(gp["end"])]])
    if len(gp):
        out["gp"] = flow_table(gp)
    for c in ("assets", "equity"):
        if c in by:
            out[c] = level_table(by[c])
    if "shares" in by:
        out["shares"] = share_table(by["shares"])
    return out


def point_in_time(t: pd.DataFrame) -> pd.DataFrame:
    """Add the date each row became usable; drop rows that were already old news."""
    t = t.dropna(subset=["end", "filed"]).copy()
    t["filed"] = t["filed"].astype("datetime64[ns]")
    t = t.sort_values(["filed", "end"])
    newest_before = t["end"].cummax().shift(1)
    t = t[newest_before.isna() | (t["end"] > newest_before)]
    t["avail"] = next_bday(t["filed"])
    return t


# --------------------------------------------------------------------------
# Many companies: values as of each sample date
# --------------------------------------------------------------------------
def asof_wide(long: pd.DataFrame, cols: list[str], dates: pd.DatetimeIndex,
              tickers: list[str], tolerance: pd.Timedelta) -> dict[str, pd.DataFrame]:
    empty = {c: pd.DataFrame(np.nan, index=dates, columns=tickers) for c in cols}
    if long is None or long.empty:
        return empty
    grid = pd.DataFrame({
        "date": np.repeat(dates.to_numpy().astype("datetime64[ns]"), len(tickers)),
        "ticker": np.tile(np.asarray(tickers, dtype=object), len(dates)),
    })
    right = long[["ticker", "avail"] + cols].copy()
    right["avail"] = right["avail"].astype("datetime64[ns]")
    right = right.dropna(subset=["avail"]).sort_values("avail", kind="stable")
    m = pd.merge_asof(grid, right, left_on="date", right_on="avail", by="ticker",
                      direction="backward", tolerance=tolerance)
    out = {}
    for c in cols:
        w = m.pivot(index="date", columns="ticker", values=c)
        out[c] = w.reindex(index=dates, columns=tickers).astype(float)
    return out


def split_factor(splits: pd.Series):
    """Function: date -> product of all stock splits AFTER that date."""
    s = splits.fillna(0).to_numpy(dtype=float)
    s = np.where(s > 0, s, 1.0)
    suffix = np.append(np.cumprod(s[::-1])[::-1], 1.0)
    idx = splits.index.to_numpy().astype("datetime64[ns]")

    def f(dates) -> np.ndarray:
        pos = np.searchsorted(idx, np.asarray(dates, dtype="datetime64[ns]"), side="right")
        return suffix[pos]
    return f


def earnings_reaction(close: pd.DataFrame, market: pd.Series,
                      dates_by_ticker: dict[str, list]) -> pd.DataFrame:
    """Stock move minus market move, from the day before to the day after each
    earnings date. That covers releases before the open and after the close."""
    idx = close.index
    n = len(idx)
    m = market.reindex(idx).ffill().to_numpy()
    rows = []
    for t, ds in dates_by_ticker.items():
        if t not in close.columns or not len(ds):
            continue
        ds = pd.DatetimeIndex(pd.to_datetime(ds)).sort_values().unique()
        keep = np.append(True, np.diff(ds.to_numpy()) > np.timedelta64(5, "D"))
        ds = ds[keep]
        c = close[t].to_numpy()
        pos = idx.searchsorted(ds.to_numpy().astype("datetime64[ns]"), side="left")
        for d, p in zip(ds, pos):
            if p < 1 or p + 1 >= n:
                continue
            a, b, ma, mb = c[p - 1], c[p + 1], m[p - 1], m[p + 1]
            if not (np.isfinite([a, b, ma, mb]).all() and a > 0 and ma > 0):
                continue
            rows.append((t, idx[p + 1], (b / a) - (mb / ma), idx[p]))
    return pd.DataFrame(rows, columns=["ticker", "avail", "ear", "ear_date"])


def surprise_table(yahoo: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for t, df in (yahoo or {}).items():
        if df is None or df.empty:
            continue
        d = df.dropna(subset=["reported"]).copy()
        if d.empty:
            continue
        s = pd.to_numeric(d["surprise"], errors="coerce") / 100
        calc = (d["reported"] - d["estimate"]) / d["estimate"].abs().where(d["estimate"].abs() > 0.01)
        s = s.fillna(calc).clip(-1, 1)
        day = pd.to_datetime(d["date"]).dt.normalize()
        rows.append(pd.DataFrame({"ticker": t, "avail": next_bday(day).to_numpy(),
                                  "eps_surprise": s.to_numpy(), "surprise_date": day.to_numpy()}))
    if not rows:
        return pd.DataFrame(columns=["ticker", "avail", "eps_surprise", "surprise_date"])
    return pd.concat(rows, ignore_index=True).dropna(subset=["eps_surprise"])


def next_earnings(yahoo: dict[str, pd.DataFrame], today: pd.Timestamp) -> dict[str, str]:
    out = {}
    for t, df in (yahoo or {}).items():
        if df is None or df.empty:
            continue
        up = pd.to_datetime(df.loc[df["reported"].isna(), "date"])
        up = up[up.dt.normalize() >= today.normalize()]
        if len(up):
            out[t] = up.min().date().isoformat()
    return out


@dataclass
class Fundamentals:
    features: dict[str, pd.DataFrame]          # name -> sample dates x tickers
    last: pd.DataFrame                         # plain values on the last day, for the report
    coverage: dict = field(default_factory=dict)
    next_earnings: dict = field(default_factory=dict)


def build(dates: pd.DatetimeIndex, tickers: list[str], close: pd.DataFrame,
          close_split: pd.DataFrame, volume: pd.DataFrame, splits: pd.DataFrame,
          market: pd.Series, cik_of: dict[str, int], sec_data: dict[int, dict],
          yahoo: dict[str, pd.DataFrame] | None) -> Fundamentals:
    tickers = list(tickers)
    long: dict[str, list] = {k: [] for k in ("rev", "ni", "gp", "ocf", "assets", "equity", "shares")}
    tables_by_cik: dict[int, dict] = {}
    for t in tickers:
        cik = cik_of.get(t)
        if cik is None or pd.isna(cik):
            continue
        cik = int(cik)
        if cik not in tables_by_cik:
            facts = (sec_data.get(cik) or {}).get("facts")
            try:
                tables_by_cik[cik] = company_tables(facts)
            except Exception as exc:  # one odd filer must not stop the run
                log.warning("could not read filings for %s: %s", t, exc)
                tables_by_cik[cik] = {}
        for name, tab in tables_by_cik[cik].items():
            if tab is None or tab.empty:
                continue
            tab = point_in_time(tab).assign(ticker=t)
            if name == "shares":
                sf = split_factor(splits[t]) if t in splits.columns else (lambda d: np.ones(len(d)))
                tab["val"] = tab["val"] * sf(tab["filed"]) * SHARE_BASIS.get(t, 1.0)
            long[name].append(tab)
    long = {k: (pd.concat(v, ignore_index=True) if v else None) for k, v in long.items()}

    w = {}
    for name, cols in (("rev", ["ttm", "growth"]), ("ni", ["ttm", "sue"]), ("gp", ["ttm"]),
                       ("ocf", ["ttm"]), ("assets", ["val", "growth"]), ("equity", ["val"]),
                       ("shares", ["val"])):
        for c, frame in asof_wide(long[name], cols, dates, tickers, STALE).items():
            w[f"{name}_{c}"] = frame

    px = close_split.reindex(index=dates, columns=tickers)
    mcap = px * w["shares_val"]
    dollars = (close_split * volume).rolling(60, min_periods=40).mean()
    turnover = dollars.reindex(index=dates, columns=tickers) / mcap
    bad = ~((turnover >= TURNOVER_OK[0]) & (turnover <= TURNOVER_OK[1]))
    n_bad = int((bad & mcap.notna()).iloc[-1].sum())
    if n_bad:
        log.info("market value looks wrong for %d stocks today (share count mismatch); "
                 "their value signals are left out", n_bad)
    mcap = mcap.where(~bad & (mcap > 0))

    with np.errstate(divide="ignore", invalid="ignore"):
        eq = w["equity_val"].where(w["equity_val"] > 0)
        assets = w["assets_val"].where(w["assets_val"] > 0)
        feats = {
            "ey": w["ni_ttm"] / mcap,
            "bm": w["equity_val"] / mcap,
            "sp": w["rev_ttm"] / mcap,
            "cfp": w["ocf_ttm"] / mcap,
            "roe": w["ni_ttm"] / eq,
            "gpa": w["gp_ttm"] / assets,
            "rev_g": w["rev_growth"],
            "asset_g": w["assets_growth"],
            "accruals": (w["ni_ttm"] - w["ocf_ttm"]) / assets,
            "sue": w["ni_sue"],
        }

    # earnings day reaction: SEC 8-K dates, Yahoo dates where SEC has none
    dates_by: dict[str, list] = {}
    for t in tickers:
        cik = cik_of.get(t)
        ds = list((sec_data.get(int(cik)) or {}).get("earnings", [])) if cik is not None and not pd.isna(cik) else []
        if len(ds) < 4 and yahoo and t in yahoo and yahoo[t] is not None:
            y = yahoo[t]
            ds = list(pd.to_datetime(y.loc[y["reported"].notna(), "date"]).dt.normalize())
        dates_by[t] = ds
    ear = earnings_reaction(close, market, dates_by)
    if len(ear):
        ear["ear_date_num"] = ear["ear_date"].astype("datetime64[ns]").astype("int64").astype(float)
    ew = asof_wide(ear if len(ear) else None, ["ear", "ear_date_num"], dates, tickers, EARN_WINDOW)
    feats["ear"] = ew["ear"]
    sur = surprise_table(yahoo)
    if len(sur):
        sur["surprise_date_num"] = sur["surprise_date"].astype("datetime64[ns]").astype("int64").astype(float)
    sw = asof_wide(sur if len(sur) else None, ["eps_surprise", "surprise_date_num"], dates, tickers, EARN_WINDOW)
    feats["eps_surprise"] = sw["eps_surprise"]

    feats = {k: v.replace([np.inf, -np.inf], np.nan) for k, v in feats.items()}

    # plain values on the last day, for the report
    i = -1
    with np.errstate(divide="ignore", invalid="ignore"):
        ni, rev, gp = w["ni_ttm"].iloc[i], w["rev_ttm"].iloc[i], w["gp_ttm"].iloc[i]
        last = pd.DataFrame({
            "pe": (mcap.iloc[i] / ni).where(ni > 0),
            "ps": (mcap.iloc[i] / rev).where(rev > 0),
            "pb": (mcap.iloc[i] / w["equity_val"].iloc[i]).where(w["equity_val"].iloc[i] > 0),
            "rev_growth": w["rev_growth"].iloc[i],
            "gross_margin": (gp / rev).where(rev > 0),
            "roe": feats["roe"].iloc[i],
            "sue": feats["sue"].iloc[i],
            "last_earnings": pd.to_datetime(ew["ear_date_num"].iloc[i], errors="coerce"),
            "earnings_move": feats["ear"].iloc[i],
            "eps_surprise": feats["eps_surprise"].iloc[i],
        }, index=tickers)
    last = last.replace([np.inf, -np.inf], np.nan)
    last["last_earnings"] = last["last_earnings"].dt.date.astype(str).replace("NaT", "")

    coverage = {k: float(v.iloc[-1].notna().mean()) for k, v in feats.items()}
    coverage["sec_companies"] = int(sum(1 for t in tickers if w["ni_ttm"][t].notna().any()))
    coverage["yahoo_surprise"] = int(sur["ticker"].nunique()) if len(sur) else 0
    coverage["tickers"] = len(tickers)
    nxt = next_earnings(yahoo, pd.Timestamp(dates[-1])) if yahoo else {}
    return Fundamentals(features=feats, last=last, coverage=coverage, next_earnings=nxt)


# --------------------------------------------------------------------------
# Demo data (no internet)
# --------------------------------------------------------------------------
def demo_sources(close: pd.DataFrame, tickers: list[str], seed: int = 5):
    """Made-up filings in the same shape SEC and Yahoo give us."""
    rng = np.random.default_rng(seed)
    start, end = close.index[0], close.index[-1]
    q_ends = pd.date_range(start - pd.DateOffset(years=1), end, freq="QE")
    sec_data, yahoo, cik_of = {}, {}, {}
    for k, t in enumerate(tickers):
        cik = 900000 + k
        cik_of[t] = cik
        shares = 5e8
        rev0 = close[t].dropna().iloc[0] * shares * rng.uniform(0.1, 0.6)
        margin = rng.uniform(0.05, 0.3)
        rows, edates, yrows = [], [], []
        rev = rev0
        for e in q_ends:
            s = (e - pd.DateOffset(months=3)) + pd.Timedelta(days=1)
            rev *= np.exp(rng.normal(0.01, 0.05))
            ni = rev * (margin + rng.normal(0, 0.03))
            filed = e + pd.Timedelta(days=int(rng.integers(28, 45)))
            fy_start = pd.Timestamp(e.year, 1, 1)
            for concept, val in (("rev", rev), ("ni", ni), ("gp", rev * 0.4)):
                rows.append((concept, 0, s, e, val, filed))
            rows.append(("ocf", 0, fy_start, e, ni * 1.1 * e.quarter, filed))  # year to date
            rows.append(("assets", 0, pd.NaT, e, rev * 8, filed))
            rows.append(("equity", 0, pd.NaT, e, rev * 3, filed))
            rows.append(("shares", 0, s, e, shares, filed))
            ed = e + pd.Timedelta(days=int(rng.integers(18, 27)))
            edates.append(ed.date().isoformat())
            est = ni / shares
            yrows.append((ed + pd.Timedelta(hours=16), est, est * (1 + rng.normal(0.03, 0.08))))
        facts = pd.DataFrame(rows, columns=["concept", "prio", "start", "end", "val", "filed"])
        sec_data[cik] = {"facts": facts, "earnings": edates}
        y = pd.DataFrame(yrows, columns=["date", "estimate", "reported"])
        y["surprise"] = (y["reported"] / y["estimate"] - 1) * 100
        nxt = pd.DataFrame([(end + pd.Timedelta(days=20), 1.0, np.nan, np.nan)], columns=y.columns)
        yahoo[t] = pd.concat([y, nxt], ignore_index=True)
    return sec_data, yahoo, cik_of

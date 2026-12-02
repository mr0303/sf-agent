"""The forecasting model.

Idea in plain words
-------------------
1. For every stock, on every sample day, measure a few things from its price
   history (trend, recent pull-back, how jumpy it is, and so on).
2. Compare stocks with each other on the same day (rank them).
3. Learn from history which mix of those measures went with beating the
   average stock over the next 21 trading days (about one month).
4. Test honestly: train on the past only, forecast the next year, repeat.
5. Turn today's score into an expected price, a likely range and a chance
   of going up, using how wrong the model was in the test.

No price history from the future is ever used to build a forecast.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

log = logging.getLogger(__name__)

HORIZON = 21          # trading days ahead (about one month), the main forecast
STEP = 7              # take one sample every 7 trading days
H_STEPS = HORIZON // STEP   # horizon measured in samples (3)
# all forecast horizons: suffix used in column names -> trading days
HORIZONS = {"": 21, "_2m": 42, "_3m": 63}
HORIZON_NAME = {"": "1 month", "_2m": "2 months", "_3m": "3 months"}
MIN_HISTORY = 252     # a stock needs about a year of prices before we score it
MIN_TRAIN_STEPS = 100  # about 3 years of samples before the first test

PRICE_FEATURES = [
    "mom_12_1", "mom_6_1", "mom_3m", "rev_1m", "rev_1w", "vol_20", "vol_60",
    "high_52w", "ma_50_200", "px_ma200", "rsi_14", "beta_252", "volume_trend",
    "sector_mom",
]
FEATURES = PRICE_FEATURES  # old name

# feature -> (what a high value means, what a low value means)
PLAIN = {
    "mom_12_1": ("strong 12-month trend", "weak 12-month trend"),
    "mom_6_1": ("strong 6-month trend", "weak 6-month trend"),
    "mom_3m": ("strong 3-month run", "weak last 3 months"),
    "rev_1m": ("big gain in the last month", "dip in the last month"),
    "rev_1w": ("jump in the last week", "drop in the last week"),
    "vol_20": ("very jumpy lately", "calm lately"),
    "vol_60": ("jumpy price", "steady price"),
    "high_52w": ("near its 52-week high", "far below its 52-week high"),
    "ma_50_200": ("50-day average above 200-day", "50-day average below 200-day"),
    "px_ma200": ("price above 200-day average", "price below 200-day average"),
    "rsi_14": ("overbought (high RSI)", "oversold (low RSI)"),
    "beta_252": ("moves more than the market", "moves less than the market"),
    "volume_trend": ("trading volume rising", "trading volume fading"),
    "sector_mom": ("its sector is strong", "its sector is weak"),
    "ey": ("cheap vs its profits", "expensive vs its profits"),
    "bm": ("cheap vs its book value", "expensive vs its book value"),
    "sp": ("cheap vs its sales", "expensive vs its sales"),
    "cfp": ("strong cash flow for its price", "weak cash flow for its price"),
    "roe": ("high return on equity", "low return on equity"),
    "gpa": ("high gross profit per dollar of assets", "low gross profit per dollar of assets"),
    "rev_g": ("sales growing fast", "sales growing slowly or shrinking"),
    "asset_g": ("balance sheet growing fast", "balance sheet growing slowly"),
    "accruals": ("profit not backed by cash", "profit well backed by cash"),
    "sue": ("profit well up vs a year ago", "profit down vs a year ago"),
    "ear": ("stock jumped on its last earnings", "stock fell on its last earnings"),
    "eps_surprise": ("beat analyst estimates", "missed analyst estimates"),
}

# short names for tables
LABEL = {
    "mom_12_1": "12-month trend", "mom_6_1": "6-month trend", "mom_3m": "3-month move",
    "rev_1m": "Last month's move", "rev_1w": "Last week's move", "vol_20": "Jumpiness (1 month)",
    "vol_60": "Jumpiness (3 months)", "high_52w": "Distance from 52-week high",
    "ma_50_200": "50-day vs 200-day average", "px_ma200": "Price vs 200-day average",
    "rsi_14": "RSI (overbought / oversold)", "beta_252": "Moves with the market (beta)",
    "volume_trend": "Trading volume trend", "sector_mom": "Sector's 3-month move",
    "ey": "Profit / market value (inverse P/E)", "bm": "Book value / market value",
    "sp": "Sales / market value", "cfp": "Cash flow / market value",
    "roe": "Return on equity", "gpa": "Gross profit / assets", "rev_g": "Sales growth (1 year)",
    "asset_g": "Asset growth (1 year)", "accruals": "Profit not backed by cash (accruals)",
    "sue": "Quarterly profit vs a year ago", "ear": "Stock move on last earnings",
    "eps_surprise": "EPS vs analyst estimate",
}
GROUP = {**{f: "Price" for f in PRICE_FEATURES},
         **{f: "Fundamentals" for f in ("ey", "bm", "sp", "cfp", "roe", "gpa", "rev_g", "asset_g", "accruals")},
         **{f: "Earnings" for f in ("sue", "ear", "eps_surprise")}}


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def raw_features(close: pd.DataFrame, volume: pd.DataFrame, sectors: pd.Series) -> dict:
    """Price-based measures. Each one uses only data up to that day."""
    logp = np.log(close)
    r = logp.diff()
    mkt = r.mean(axis=1)  # average daily move of all stocks

    f: dict[str, pd.DataFrame] = {}
    f["mom_12_1"] = logp.shift(21) - logp.shift(252)
    f["mom_6_1"] = logp.shift(21) - logp.shift(126)
    f["mom_3m"] = logp - logp.shift(63)
    f["rev_1m"] = logp - logp.shift(21)
    f["rev_1w"] = logp - logp.shift(5)
    f["vol_20"] = r.rolling(20, min_periods=15).std() * np.sqrt(252)
    f["vol_60"] = r.rolling(60, min_periods=40).std() * np.sqrt(252)
    f["high_52w"] = close / close.rolling(252, min_periods=200).max() - 1
    ma50 = close.rolling(50, min_periods=40).mean()
    ma200 = close.rolling(200, min_periods=150).mean()
    f["ma_50_200"] = ma50 / ma200 - 1
    f["px_ma200"] = close / ma200 - 1

    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14).mean()
    f["rsi_14"] = 100 - 100 / (1 + up / down.replace(0, np.nan))

    w = dict(window=252, min_periods=200)
    cov = r.mul(mkt, axis=0).rolling(**w).mean() - r.rolling(**w).mean().mul(
        mkt.rolling(**w).mean(), axis=0
    )
    f["beta_252"] = cov.div(mkt.rolling(**w).var(ddof=0), axis=0)

    dollars = close * volume
    f["volume_trend"] = np.log(
        dollars.rolling(20, min_periods=15).mean()
        / dollars.rolling(120, min_periods=90).mean()
    )

    sec = sectors.reindex(close.columns).fillna("Unknown")
    sector_mom = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for s in sec.unique():
        cols = sec.index[sec == s]
        sector_mom[cols] = np.repeat(
            f["mom_3m"][cols].mean(axis=1).to_numpy()[:, None], len(cols), axis=1
        )
    f["sector_mom"] = sector_mom
    return f


@dataclass
class Panel:
    data: pd.DataFrame        # one row per (date, ticker)
    dates: pd.DatetimeIndex   # the sample days
    raw_last: pd.DataFrame    # un-ranked features on the last day
    features: list = field(default_factory=lambda: list(PRICE_FEATURES))
    horizon: int = HORIZON

    @property
    def h_steps(self) -> int:
        return max(1, self.horizon // STEP)


def sample_positions(n: int) -> np.ndarray:
    """Every STEP-th trading day, always including the last one."""
    return np.arange(n - 1, MIN_HISTORY, -STEP)[::-1]


def sample_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index[sample_positions(len(index))]


def _rank(f: pd.DataFrame, groups: pd.Series | None) -> pd.DataFrame:
    """Percent rank across stocks on each date (-0.5 to +0.5).
    With groups: rank within each sector (sectors with < 5 stocks use the overall rank)."""
    overall = f.rank(axis=1, pct=True)
    if groups is None:
        return overall - 0.5
    g = groups.reindex(f.columns).fillna("Unknown")
    within = f.T.groupby(g.to_numpy()).rank(pct=True).T
    small = g.map(g.value_counts()) < 5
    within.loc[:, small.to_numpy()] = overall.loc[:, small.to_numpy()]
    return within - 0.5


def build_panel(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    sectors: pd.Series,
    market_close: pd.Series | None = None,
    extra: dict[str, pd.DataFrame] | None = None,
    sector_neutral: set | frozenset = frozenset(),
    min_coverage: float = 0.2,
    horizon: int = HORIZON,
) -> Panel:
    """extra: more inputs, already as of each sample date (dates x tickers).
    horizon: how many trading days ahead to forecast (21 = 1 month, 63 = 3 months)."""
    close = close.sort_index()
    volume = volume.reindex_like(close)
    n = len(close)
    h_steps = max(1, horizon // STEP)
    scale = horizon / HORIZON
    if n < MIN_HISTORY + STEP * (MIN_TRAIN_STEPS + 3 * h_steps):
        raise ValueError(
            f"need at least ~{(MIN_HISTORY + STEP * (MIN_TRAIN_STEPS + 9)) // 252 + 1} "
            f"years of daily prices, got {n} days"
        )
    feats = raw_features(close, volume, sectors)
    logp = np.log(close)

    idx = sample_positions(n)  # last day is always a sample
    dates = close.index[idx]
    px = close.iloc[idx]
    valid = feats["mom_12_1"].iloc[idx].notna() & px.notna()

    fwd = (logp.shift(-horizon) - logp).iloc[idx].where(valid)   # what happened next
    excess = fwd.sub(fwd.mean(axis=1), axis=0)                    # vs average stock
    spread = excess.std(axis=1)                                   # how far apart stocks ended
    y = excess.div(spread, axis=0).clip(-3, 3)                    # learning target

    vol60 = feats["vol_60"].iloc[idx].where(valid)
    sigma = np.sqrt(horizon / 252) * (
        0.7 * vol60 + 0.3 * np.repeat(vol60.median(axis=1).to_numpy()[:, None], vol60.shape[1], 1)
    )

    # market's own average monthly move, using only months already finished
    if market_close is not None and market_close.notna().sum() > MIN_HISTORY:
        m = np.log(market_close.reindex(close.index).ffill())
        mkt_fwd = (m.shift(-horizon) - m).iloc[idx]
    else:
        mkt_fwd = fwd.mean(axis=1)
    drift = (
        mkt_fwd.shift(h_steps).expanding(min_periods=12).mean()
        .clip(-0.005 * scale, 0.015 * scale).fillna(0.006 * scale)
    )
    spread_est = spread.shift(h_steps).rolling(36, min_periods=6).median()
    spread_est = spread_est.fillna(spread.shift(h_steps).expanding().median()).fillna(0.07 * np.sqrt(scale))

    mi = pd.MultiIndex.from_product([dates, close.columns], names=["date", "ticker"])
    sampled = {k: feats[k].iloc[idx] for k in PRICE_FEATURES}
    features = list(PRICE_FEATURES)
    raw_last = pd.DataFrame({k: v.iloc[-1] for k, v in feats.items()})
    for k, frame in (extra or {}).items():
        frame = frame.reindex(index=dates, columns=close.columns)
        cover = frame.where(valid).notna().to_numpy().sum() / max(valid.to_numpy().sum(), 1)
        if cover < min_coverage:
            log.info("input %s left out: data for only %.0f%% of stock-dates", k, 100 * cover)
            continue
        sampled[k] = frame
        features.append(k)
        raw_last[k] = frame.iloc[-1]
    cols = {
        k: _rank(sampled[k].where(valid), sectors if k in sector_neutral else None).to_numpy().ravel()
        for k in features
    }
    cols.update(
        y=y.to_numpy().ravel(),
        fwd=fwd.to_numpy().ravel(),
        sigma=sigma.to_numpy().ravel(),
        price=px.to_numpy().ravel(),
    )
    data = pd.DataFrame(cols, index=mi)
    ncol = close.shape[1]
    data["k"] = np.repeat(np.arange(len(idx)), ncol)
    data["drift"] = np.repeat(drift.to_numpy(), ncol)
    data["spread"] = np.repeat(spread_est.to_numpy(), ncol)
    data = data[valid.to_numpy().ravel() & data["sigma"].notna().to_numpy()]

    return Panel(data=data, dates=dates, raw_last=raw_last, features=features, horizon=horizon)


# --------------------------------------------------------------------------
# Model: two simple learners, averaged
# --------------------------------------------------------------------------
@dataclass
class Fitted:
    gb: HistGradientBoostingRegressor
    ridge: Ridge
    features: list

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features]
        return 0.5 * self.gb.predict(X) + 0.5 * self.ridge.predict(X.fillna(0.0))


def fit(train: pd.DataFrame, features: list[str]) -> Fitted:
    X, y = train[features], train["y"]
    gb = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=150,
        min_samples_leaf=max(50, len(train) // 400),
        l2_regularization=1.0, random_state=0,
    ).fit(X, y)
    ridge = Ridge(alpha=100.0).fit(X.fillna(0.0), y)
    return Fitted(gb, ridge, list(features))


def _prob_up(mu: np.ndarray, sigma: np.ndarray, errors: np.ndarray | None) -> np.ndarray:
    """Chance the return is above zero, from the spread of past forecast errors."""
    x = -mu / sigma
    if errors is None or len(errors) < 500:
        from scipy.stats import norm
        return 1 - norm.cdf(x)
    srt = np.sort(errors)
    return 1 - np.searchsorted(srt, x, side="right") / len(srt)


def _band(errors: np.ndarray | None) -> tuple[float, float]:
    """10th and 90th percentile of past errors (in units of each stock's sigma)."""
    if errors is None or len(errors) < 500:
        return -1.2816, 1.2816
    return float(np.quantile(errors, 0.10)), float(np.quantile(errors, 0.90))


# --------------------------------------------------------------------------
# Honest test: walk forward through history
# --------------------------------------------------------------------------
@dataclass
class Backtest:
    oos: pd.DataFrame                  # forecasts made without seeing the future
    by_date: pd.DataFrame
    by_year: pd.DataFrame
    summary: dict = field(default_factory=dict)
    errors: np.ndarray | None = None   # used to size ranges for today's forecast
    features: list = field(default_factory=list)
    horizon: int = HORIZON


def walk_forward(panel: Panel, top_n: int = 20, features: list[str] | None = None) -> Backtest:
    features = list(features or panel.features)
    d = panel.data
    done = d[d["fwd"].notna()]
    k_all = np.sort(done["k"].unique())
    k_last = int(d["k"].max())
    hs = panel.h_steps
    # test days spaced one horizon apart, so test periods do not overlap
    test_k = np.array([k for k in k_all if (k_last - k) % hs == 0 and k >= MIN_TRAIN_STEPS])
    if len(test_k) < 6:
        raise ValueError("not enough history to test the model; use more years")
    k_to_year = {k: panel.dates[k].year for k in test_k}

    parts, errors_so_far = [], None
    for year in sorted(set(k_to_year.values())):
        ks = [k for k in test_k if k_to_year[k] == year]
        # train only on samples whose "what happened next" was known by then
        train = done[done["k"] <= ks[0] - hs]
        if train["k"].nunique() < MIN_TRAIN_STEPS - hs:
            continue
        model = fit(train, features)
        test = done[done["k"].isin(ks)].copy()
        test["score"] = model.predict(test)
        test["mu"] = test["drift"] + test["score"] * test["spread"]
        lo, hi = _band(errors_so_far)
        test["lo"] = test["mu"] + lo * test["sigma"]
        test["hi"] = test["mu"] + hi * test["sigma"]
        test["p_up"] = _prob_up(test["mu"].to_numpy(), test["sigma"].to_numpy(), errors_so_far)
        test["err"] = (test["fwd"] - test["mu"]) / test["sigma"]
        parts.append(test)
        errors_so_far = np.concatenate([p["err"].to_numpy() for p in parts])
    if not parts:
        raise ValueError("not enough history to test the model; use more years")
    oos = pd.concat(parts)

    rows = []
    for date, g in oos.groupby(level="date"):
        n = min(top_n, max(5, len(g) // 10))
        ranked = g.sort_values("score", ascending=False)
        avg = g["fwd"].mean()
        rows.append(
            {
                "date": date,
                "ic": g["score"].rank().corr(g["fwd"].rank()),
                "top": np.expm1(ranked["fwd"].head(n)).mean(),
                "bottom": np.expm1(ranked["fwd"].tail(n)).mean(),
                "all": np.expm1(g["fwd"]).mean(),
                "avg_log": avg,
                "n": len(g),
            }
        )
    by_date = pd.DataFrame(rows).set_index("date")
    by_date["top_vs_all"] = by_date["top"] - by_date["all"]
    by_date["bottom_vs_all"] = by_date["bottom"] - by_date["all"]

    by_year = by_date.groupby(by_date.index.year).agg(
        months=("ic", "size"), ic=("ic", "mean"),
        top_vs_all=("top_vs_all", "mean"), bottom_vs_all=("bottom_vs_all", "mean"),
    )

    ic = by_date["ic"].dropna()
    t_stat = ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)) if len(ic) > 2 and ic.std() > 0 else 0.0
    later = oos[oos.index.get_level_values("date").year > min(k_to_year.values())]
    cov_src = later if len(later) > 1000 else oos
    buckets = []
    for lo, hi, label in ((0, .45, "below 45%"), (.45, .55, "45% to 55%"),
                          (.55, .65, "55% to 65%"), (.65, 1.01, "above 65%")):
        b = cov_src[(cov_src["p_up"] >= lo) & (cov_src["p_up"] < hi)]
        buckets.append({"said": label, "count": len(b),
                        "went_up": float((b["fwd"] > 0).mean()) if len(b) else np.nan})
    summary = {
        "start": oos.index.get_level_values("date").min(),
        "end": oos.index.get_level_values("date").max(),
        "months": int(len(by_date)),
        "ic_mean": float(ic.mean()),
        "ic_t": float(t_stat),
        "ic_positive": float((ic > 0).mean()),
        "top_vs_all": float(by_date["top_vs_all"].mean()),
        "top_win_rate": float((by_date["top_vs_all"] > 0).mean()),
        "bottom_vs_all": float(by_date["bottom_vs_all"].mean()),
        "range_hit": float(((cov_src["fwd"] >= cov_src["lo"]) & (cov_src["fwd"] <= cov_src["hi"])).mean()),
        "base_up": float((oos["fwd"] > 0).mean()),
        "buckets": buckets,
        "top_n": top_n,
    }
    return Backtest(oos=oos, by_date=by_date, by_year=by_year, summary=summary,
                    errors=oos["err"].dropna().to_numpy(), features=features,
                    horizon=panel.horizon)


def signal_table(panel: Panel, bt: Backtest) -> pd.DataFrame:
    """Each input on its own: did a higher value go with a better next month?"""
    d = panel.data[panel.data.index.get_level_values("date").isin(bt.by_date.index)]
    rows = []
    for f in panel.features:
        sub = d[[f, "fwd"]].dropna()
        ics = []
        for _, g in sub.groupby(level="date"):
            if len(g) >= 20:
                ics.append(g[f].rank().corr(g["fwd"].rank()))
        ics = pd.Series(ics, dtype=float).dropna()
        sd = ics.std(ddof=1) if len(ics) > 2 else np.nan
        rows.append({
            "feature": f, "group": GROUP.get(f, ""), "label": LABEL.get(f, f),
            "ic": ics.mean() if len(ics) else np.nan,
            "t": ics.mean() / sd * np.sqrt(len(ics)) if sd and sd > 0 else np.nan,
            "months": len(ics), "coverage": float(d[f].notna().mean()),
        })
    return pd.DataFrame(rows).set_index("feature")


def verdict(s: dict) -> str:
    """One honest line on how much to trust the model."""
    if s["ic_mean"] > 0.02 and s["ic_t"] > 2:
        return ("Small but consistent edge in the back-test. Better than a coin flip, "
                "far from certain.")
    if s["ic_mean"] > 0.005:
        return ("Weak edge in the back-test, not statistically solid. "
                "Treat the ranking as a hint, not a signal.")
    return ("No real edge in the back-test. Treat these forecasts as no better "
            "than chance.")


# --------------------------------------------------------------------------
# Today's forecast
# --------------------------------------------------------------------------
def forecast_latest(panel: Panel, bt: Backtest) -> pd.DataFrame:
    d = panel.data
    k_last = int(d["k"].max())
    train = d[(d["k"] <= k_last - panel.h_steps) & d["fwd"].notna()]
    features = bt.features or panel.features
    model = fit(train, features)
    now = d[d["k"] == k_last].droplevel("date").copy()
    now["score"] = model.predict(now)
    now["vs_market"] = now["score"] * now["spread"]
    mu = now["drift"] + now["vs_market"]
    lo, hi = _band(bt.errors)

    out = pd.DataFrame(index=now.index)
    out["price"] = now["price"]
    out["exp_price"] = now["price"] * np.exp(mu)
    out["low"] = now["price"] * np.exp(mu + lo * now["sigma"])
    out["high"] = now["price"] * np.exp(mu + hi * now["sigma"])
    out["exp_return"] = np.expm1(mu)
    out["vs_market"] = np.expm1(now["vs_market"])
    out["p_up"] = _prob_up(mu.to_numpy(), now["sigma"].to_numpy(), bt.errors)
    out["score"] = now["score"]
    out["rank"] = out["score"].rank(ascending=False).astype(int)

    # plain-words reasons, from the linear half of the model
    contrib = now[features].fillna(0.0) * model.ridge.coef_
    reasons = []
    for t, row in contrib.iterrows():
        sign = 1 if out.at[t, "score"] >= 0 else -1
        best = (row * sign).sort_values(ascending=False).head(3)
        words = [PLAIN[f][0 if now.at[t, f] >= 0 else 1] for f, v in best.items() if v > 0]
        reasons.append("; ".join(words) if words else "no single strong driver")
    out["why"] = reasons

    raw = panel.raw_last.reindex(out.index)
    out["trend_12m"] = np.expm1(raw["mom_12_1"])
    out["move_1m"] = np.expm1(raw["rev_1m"])
    out["volatility"] = raw["vol_60"]
    return out.sort_values("rank")

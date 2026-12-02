"""Tests. They use made-up data, so they need no internet."""
import numpy as np
import pandas as pd
import pytest

from stock_agent import data, model, pipeline, universe


@pytest.fixture(scope="module")
def demo():
    close, volume, uni = data.demo_prices(n_tickers=60, years=7, seed=3)
    return close, volume, uni.set_index("ticker")


def test_yahoo_symbols():
    assert universe.to_yahoo("brk.b ") == "BRK-B"
    assert universe.to_yahoo("AAPL") == "AAPL"


def test_snapshot_loads():
    df = universe._from_snapshot()
    assert len(df) > 450
    assert {"ticker", "name", "sector"} <= set(df.columns)
    assert "BRK-B" in set(df["ticker"])


def test_features_do_not_see_the_future(demo):
    close, volume, uni = demo
    stocks = close.drop(columns="SPY")
    vol = volume[stocks.columns]
    cut = len(stocks) - 100
    full = model.raw_features(stocks, vol, uni["sector"])
    past_only = model.raw_features(stocks.iloc[: cut + 1], vol.iloc[: cut + 1], uni["sector"])
    for name in model.FEATURES:
        a, b = full[name].iloc[cut], past_only[name].iloc[-1]
        assert np.allclose(a, b, equal_nan=True), name


def test_unfinished_months_are_not_used_for_training(demo):
    close, volume, uni = demo
    stocks = close.drop(columns="SPY")
    panel = model.build_panel(stocks, volume[stocks.columns], uni["sector"], close["SPY"])
    d = panel.data
    last = d["k"].max()
    assert d.loc[d["k"] > last - model.H_STEPS, "fwd"].isna().all()
    assert d.loc[d["k"] <= last - model.H_STEPS, "fwd"].notna().all()


def test_no_fake_edge_on_pure_noise():
    """If prices are pure coin flips, the back-test must not find an edge."""
    rng = np.random.default_rng(11)
    days, n = 7 * 252, 80
    dates = pd.bdate_range("2015-01-01", periods=days)
    cols = [f"N{i}" for i in range(n)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.015, (days, n)), 0)), dates, cols)
    volume = pd.DataFrame(rng.lognormal(14, 0.3, (days, n)), dates, cols)
    sectors = pd.Series(["A", "B"] * (n // 2), index=cols)
    bt = model.walk_forward(model.build_panel(close, volume, sectors))
    assert abs(bt.summary["ic_mean"]) < 0.03
    assert abs(bt.summary["ic_t"]) < 3
    assert 0.70 < bt.summary["range_hit"] < 0.90


def test_finds_the_trend_planted_in_demo_data(demo):
    close, volume, uni = demo
    stocks = close.drop(columns="SPY")
    panel = model.build_panel(stocks, volume[stocks.columns], uni["sector"], close["SPY"])
    bt = model.walk_forward(panel)
    assert bt.summary["ic_mean"] > 0.03
    preds = model.forecast_latest(panel, bt)
    assert len(preds) == stocks.shape[1]
    assert (preds["low"] < preds["exp_price"]).all() and (preds["exp_price"] < preds["high"]).all()
    assert preds["p_up"].between(0, 1).all()
    assert sorted(preds["rank"]) == list(range(1, len(preds) + 1))


def test_full_demo_run_and_lookup(tmp_path):
    res = pipeline.run(out_dir=tmp_path, demo=True, years=7)
    text = res["paths"]["report"].read_text()
    assert "DEMO RUN" in text and "Back-test" in text
    assert res["paths"]["history"].exists()
    top = res["preds"].index[0]
    assert top in pipeline.show([top], tmp_path)
    assert "not in the latest forecast" in pipeline.show(["NOPE"], tmp_path)


def test_live_scorecard(tmp_path, demo):
    close, _, _ = demo
    stocks = close.drop(columns="SPY")
    day = stocks.index[-40]
    px = stocks.loc[day]
    real = stocks.iloc[-40 + model.HORIZON] / px - 1
    hist = pd.DataFrame({
        "as_of": day.date().isoformat(), "price": px, "exp_price": px * (1 + real),
        "low": px * 0.5, "high": px * 2.0, "p_up": 0.6, "score": real, "rank": 1,
    })
    (tmp_path / "history").mkdir()
    hist.to_csv(tmp_path / "history" / f"{day:%Y-%m-%d}.csv", index_label="ticker")
    sc = pipeline.live_scorecard(tmp_path, stocks)
    assert sc["snapshots"] == 1
    assert sc["ic"] > 0.99          # the saved "forecast" was the true answer
    assert sc["range_hit"] == 1.0
    assert sc["top_vs_all"] > 0


def test_news_parser_handles_both_yahoo_layouts():
    new = [{"content": {"title": "T1", "pubDate": "2026-11-30T10:00:00Z",
                        "provider": {"displayName": "Reuters"},
                        "canonicalUrl": {"url": "https://example.com/1"}}}]
    old = [{"title": "T2", "publisher": "AP", "link": "https://example.com/2",
            "providerPublishTime": 1700000000}]
    assert data._news(new)[0] == {"title": "T1", "url": "https://example.com/1",
                                  "publisher": "Reuters", "date": "2026-11-30"}
    assert data._news(old)[0]["publisher"] == "AP"
    assert data._news(None) == []


def test_real_data_path_with_a_fake_yahoo(tmp_path, monkeypatch):
    """Run the non-demo path, with Yahoo, SEC and FRED replaced by fakes."""
    import yfinance as yf
    from stock_agent import fundamentals, sec

    close, volume, uni = data.demo_prices(n_tickers=50, years=7, seed=5)
    close["^VIX"], volume["^VIX"] = 18.0, 0.0
    splits = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    def fake_download(tickers, **kw):
        have = [t for t in tickers if t in close.columns]   # "MISSING" gets no data
        return pd.concat({"Adj Close": close[have], "Close": close[have], "Volume": volume[have],
                          "Stock Splits": splits[have]}, axis=1, names=["Price", "Ticker"])

    class FakeTicker:
        def __init__(self, t):
            self.info = {"targetMeanPrice": 123.0, "recommendationKey": "buy",
                         "numberOfAnalystOpinions": 30, "forwardPE": 21.5, "marketCap": 5e10}
            self.calendar = {"Earnings Date": [(pd.Timestamp.today() + pd.Timedelta(days=7)).date()]}
            self.news = [{"content": {"title": "A | headline", "provider": {"displayName": "Wire"},
                                      "canonicalUrl": {"url": "https://example.com/n"},
                                      "pubDate": "2026-11-30T00:00:00Z"}}]

    stocks = [c for c in close.columns if c.startswith("DEMO")]
    sec_data, yahoo, cik_of = fundamentals.demo_sources(close[stocks], stocks)
    monkeypatch.setattr(yf, "download", fake_download)
    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    monkeypatch.setattr(data, "fred_latest", lambda s: (4.2 if s == "DGS10" else 3.9, "2026-11-30"))
    monkeypatch.setattr(sec, "load_all", lambda ciks, *a, **k: {c: sec_data[c] for c in ciks})
    monkeypatch.setattr(data, "yahoo_earnings", lambda tickers, *a, **k: yahoo)
    listed = uni.assign(cik=[cik_of[t] for t in uni["ticker"]])
    listed = pd.concat([listed, pd.DataFrame([{"ticker": "MISSING", "name": "Gone Inc",
                                               "sector": "Tech", "cik": 1}])])
    monkeypatch.setattr(universe, "load_sp500", lambda: (listed.reset_index(drop=True), "test list"))

    res = pipeline.run(out_dir=tmp_path, years=7, top_n=5, cache_dir=tmp_path / "cache")
    text = res["paths"]["report"].read_text()
    assert "MISSING" not in res["preds"].index and len(res["preds"]) == 50
    assert "DEMO RUN" not in text
    assert "$123.00" in text and "earnings" in text and "A / headline" in text
    assert "10-year US Treasury yield" in text and "Fear gauge" in text
    assert "Prices only vs prices + fundamentals" in text and "Which inputs mattered" in text
    assert "Fundamentals (SEC filings):" in text and "SEC EDGAR" in text
    saved = pd.read_csv(res["paths"]["csv"], index_col="ticker")
    assert saved.loc[res["preds"].index[0], "rating"] == "buy"
    assert {"pe", "rev_growth", "eps_surprise", "last_earnings"} <= set(saved.columns)
    assert "Fundamentals:" in pipeline.show([res["preds"].index[0]], tmp_path)


def test_three_month_model_does_not_see_the_future(demo):
    close, volume, uni = demo
    stocks = close.drop(columns="SPY")
    panel = model.build_panel(stocks, volume[stocks.columns], uni["sector"], close["SPY"], horizon=63)
    d = panel.data
    last = d["k"].max()
    assert panel.h_steps == 9
    assert d.loc[d["k"] > last - 9, "fwd"].isna().all()       # last 3 months: outcome unknown
    assert d.loc[d["k"] <= last - 9, "fwd"].notna().all()
    bt = model.walk_forward(panel)
    dates = bt.by_date.index
    gaps = (dates[1:] - dates[:-1]).days
    assert gaps.min() >= 80                                    # test periods do not overlap
    preds = model.forecast_latest(panel, bt)
    assert (preds["high"] / preds["price"]).median() > 1.05


def test_report_has_all_horizons(tmp_path):
    res = pipeline.run(out_dir=tmp_path, demo=True, years=7)
    text = res["paths"]["report"].read_text()
    assert "1, 2 and 3 months compared" in text and "top 20 for the next 3 months" in text
    saved = pd.read_csv(res["paths"]["csv"], index_col="ticker")
    assert {"exp_price_2m", "p_up_2m", "exp_price_3m", "low_3m", "high_3m", "rank_3m", "why_3m"} <= set(saved.columns)
    hist = pd.read_csv(res["paths"]["history"], index_col="ticker")
    assert {"score_3m", "low_3m", "high_3m", "p_up_3m"} <= set(hist.columns)
    assert "Expected in 3 months" in pipeline.show([saved.index[0]], tmp_path)


def test_unfinished_trading_day_is_dropped():
    idx = pd.bdate_range("2026-11-25", "2026-12-02")
    frame = pd.DataFrame({"X": range(len(idx))}, index=idx, dtype=float)
    prices = data.Prices(frame, frame, frame, frame * 0)
    during = pipeline.drop_unfinished_day(prices, now=pd.Timestamp("2026-12-02 10:15", tz="America/New_York"))
    after = pipeline.drop_unfinished_day(prices, now=pd.Timestamp("2026-12-02 17:40", tz="America/New_York"))
    assert during.close.index[-1] == pd.Timestamp("2026-12-01")
    assert after.close.index[-1] == pd.Timestamp("2026-12-02")


def test_live_scorecard_for_3_months(tmp_path, demo):
    close, _, _ = demo
    stocks = close.drop(columns="SPY")
    day = stocks.index[-80]
    px = stocks.loc[day]
    real = stocks.iloc[-80 + 63] / px - 1
    hist = pd.DataFrame({"as_of": day.date().isoformat(), "price": px, "exp_price": px, "low": px * .9,
                         "high": px * 1.1, "p_up": .5, "score": 0.0, "rank": 1,
                         "low_3m": px * 0.5, "high_3m": px * 2, "p_up_3m": 0.6, "score_3m": real,
                         "exp_price_3m": px})
    (tmp_path / "history").mkdir()
    hist.to_csv(tmp_path / "history" / f"{day:%Y-%m-%d}.csv", index_label="ticker")
    sc = pipeline.live_scorecard(tmp_path, stocks, suffix="_3m")
    assert sc["horizon"] == "3 months" and sc["ic"] > 0.99 and sc["range_hit"] == 1.0

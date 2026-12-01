"""Tests for SEC filings and earnings inputs. No internet needed."""
import json

import numpy as np
import pandas as pd
import pytest

from stock_agent import fundamentals as fu
from stock_agent import model, sec

T = pd.Timestamp


def fact(start, end, val, filed, form="10-Q", **kw):
    d = {"end": end, "val": val, "filed": filed, "form": form, "accn": "x", "fy": 2024, "fp": "Q1"}
    if start:
        d["start"] = start
    d.update(kw)
    return d


def companyfacts():
    """A small company: 3-month sales in 10-Qs, cash flow only year-to-date."""
    rev = [fact("2023-01-01", "2023-03-31", 100, "2023-04-28"),
           fact("2023-04-01", "2023-06-30", 110, "2023-07-28"),
           fact("2023-07-01", "2023-09-30", 120, "2023-10-27"),
           fact("2023-01-01", "2023-12-31", 460, "2024-02-20", form="10-K"),   # Q4 = 130
           fact("2024-01-01", "2024-03-31", 140, "2024-04-26"),
           fact("2023-01-01", "2023-03-31", 999, "2024-04-26")]                # restated later: ignored
    ocf = [fact("2023-01-01", "2023-03-31", 10, "2023-04-28"),
           fact("2023-01-01", "2023-06-30", 25, "2023-07-28"),
           fact("2023-01-01", "2023-09-30", 45, "2023-10-27"),
           fact("2023-01-01", "2023-12-31", 70, "2024-02-20", form="10-K")]
    return {"facts": {
        "us-gaap": {
            "Revenues": {"units": {"USD": rev}},
            "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": ocf}},
            "Assets": {"units": {"USD": [fact(None, "2023-12-31", 1000, "2024-02-20", form="10-K"),
                                         fact(None, "2023-12-31", 1000, "2024-02-20", form="8-K")]}},
            "WeightedAverageNumberOfDilutedSharesOutstanding": {
                "units": {"shares": [fact("2023-10-01", "2023-12-31", 50, "2024-02-20", form="10-K")]}},
        },
        "dei": {"EntityCommonStockSharesOutstanding": {
            "units": {"shares": [fact(None, "2024-02-10", 7, "2024-02-20", form="10-K")]}}},
    }}


def test_extract_keeps_first_filing_and_periodic_reports_only():
    f = sec.extract_facts(companyfacts())
    q1 = f[(f.concept == "rev") & (f.end == T("2023-03-31")) & (f.start == T("2023-01-01"))]
    assert q1["val"].tolist() == [100]            # not the later 999 restatement
    assert (f[f.concept == "assets"]["val"] == 1000).sum() == 1   # 8-K copy dropped
    sh = f[f.concept == "shares"]
    assert set(sh["prio"]) == {0, 2}


def test_quarters_from_year_to_date_and_annual_figures():
    f = sec.extract_facts(companyfacts())
    rev = fu.quarterly(f[f.concept == "rev"])
    assert dict(zip(rev["end"].dt.strftime("%Y-%m"), rev["q"])) == {
        "2023-03": 100, "2023-06": 110, "2023-09": 120, "2023-12": 130, "2024-03": 140}
    # Q4 is only known once the 10-K is filed
    assert rev.loc[rev["end"] == T("2023-12-31"), "filed"].iloc[0] == T("2024-02-20")
    ocf = fu.quarterly(f[f.concept == "ocf"])
    assert ocf["q"].tolist() == [10, 15, 20, 25]
    t = fu.flow_table(rev)
    assert t["ttm"].tolist()[3:] == [460, 500]
    assert t.loc[4, "filed"] == T("2024-04-26")


def test_share_count_prefers_us_gaap_over_cover_page():
    f = sec.extract_facts(companyfacts())
    tab = fu.share_table(f[f.concept == "shares"])
    assert tab["val"].tolist() == [50]


def test_no_number_is_used_before_it_was_filed():
    tab = pd.DataFrame({"end": [T("2024-03-31"), T("2024-06-30")],
                        "val": [1.0, 2.0], "filed": [T("2024-05-03"), T("2024-08-02")]})  # Fri, Fri
    long = fu.point_in_time(tab).assign(ticker="X")
    dates = pd.DatetimeIndex(["2024-05-03", "2024-05-06", "2024-08-02", "2024-08-05"])
    got = fu.asof_wide(long, ["val"], dates, ["X"], pd.Timedelta(days=200))["val"]["X"].tolist()
    assert np.isnan(got[0]) and got[1] == 1.0 and got[2] == 1.0 and got[3] == 2.0


def test_old_period_filed_late_does_not_replace_newer_numbers():
    tab = pd.DataFrame({"end": [T("2024-06-30"), T("2023-06-30")],
                        "val": [2.0, 9.0], "filed": [T("2024-08-02"), T("2024-09-02")]})
    pit = fu.point_in_time(tab)
    assert pit["val"].tolist() == [2.0]


def test_split_factor_and_market_value():
    idx = pd.bdate_range("2024-01-01", periods=10)
    splits = pd.Series(0.0, index=idx)
    splits.iloc[5] = 10.0                     # 10-for-1 split on day 5
    f = fu.split_factor(splits)
    assert f([idx[0], idx[4], idx[5], idx[9]]).tolist() == [10.0, 10.0, 1.0, 1.0]


def build_one(shares_basis=1.0, ticker="AAA", split_day=None):
    """One company, price 100 then a 10-for-1 split (price 10)."""
    idx = pd.bdate_range("2019-01-01", periods=1300)
    raw = pd.Series(100.0, index=idx)
    splits = pd.Series(0.0, index=idx)
    if split_day is not None:
        raw.iloc[split_day:] = 10.0
        splits.iloc[split_day] = 10.0
    close_split = raw.copy()
    if split_day is not None:
        close_split.iloc[:split_day] = 10.0  # Yahoo back-adjusts old prices
    q_ends = pd.date_range("2018-03-31", idx[-1], freq="QE")
    rows = []
    for e in q_ends:
        filed = e + pd.Timedelta(days=30)
        n_shares = 1e9 if (split_day is None or filed < idx[split_day]) else 1e10
        rows += [("ni", 0, e - pd.DateOffset(months=3) + pd.Timedelta(days=1), e, 1e9, filed),
                 ("shares", 0, e - pd.DateOffset(months=3) + pd.Timedelta(days=1), e, n_shares / shares_basis, filed),
                 ("equity", 0, pd.NaT, e, 4e10, filed), ("assets", 0, pd.NaT, e, 8e10, filed)]
    facts = pd.DataFrame(rows, columns=sec.FACT_COLS)
    vol = pd.Series(1e7 if split_day is None else 1e7, index=idx)
    if split_day is not None:
        vol.iloc[:split_day] = 1e7  # Yahoo also back-adjusts volume
    frame = lambda s: s.to_frame(ticker)
    dates = model.sample_dates(idx)
    return fu.build(dates, [ticker], frame(raw), frame(close_split), frame(vol), frame(splits),
                    raw, {ticker: 1}, {1: {"facts": facts, "earnings": []}}, None)


def test_value_signals_are_right_through_a_stock_split():
    out = build_one(split_day=900)
    ey = out.features["ey"]["AAA"].dropna()
    # true: profit 4e9 a year, market value 100e9 -> earnings yield 0.04 before and after the split
    assert np.allclose(ey.to_numpy(), 0.04, rtol=1e-6)


def test_share_count_mismatch_is_left_out():
    out = build_one(shares_basis=1500.0)  # share count off by 1500x, like BRK-B without the fix
    assert out.features["ey"]["AAA"].notna().sum() == 0
    assert out.features["roe"]["AAA"].notna().sum() > 0   # ratios without market value still work


def test_earnings_reaction_is_stock_minus_market_over_three_days():
    idx = pd.bdate_range("2024-01-01", periods=10)
    close = pd.DataFrame({"X": [100, 100, 100, 100, 110, 121, 121, 121, 121, 121.0]}, index=idx)
    mkt = pd.Series([100, 100, 100, 100, 101, 101, 101, 101, 101, 101.0], index=idx)
    r = fu.earnings_reaction(close, mkt, {"X": [idx[4]]})
    assert r["ear"].iloc[0] == pytest.approx(0.21 - 0.01)
    assert r["avail"].iloc[0] == idx[5]       # known only after the day-after close


def test_8k_item_202_dates():
    block = {"form": ["8-K", "10-Q", "8-K", "8-K", "4"],
             "items": ["2.02,9.01", "", "5.02", "7.01, 2.02", ""],
             "filingDate": ["2024-01-25", "2024-02-01", "2024-03-01", "2024-04-25", "2024-04-26"]}
    assert sec.earnings_dates_from(block) == ["2024-01-25", "2024-04-25"]


def test_sec_load_uses_cache_and_fetches_old_pages_once(tmp_path):
    class FakeClient:
        def __init__(self):
            self.urls = []

        def get_json(self, url):
            self.urls.append(url)
            if "companyfacts" in url:
                return companyfacts()
            if url.endswith("-submissions-001.json"):
                return {"form": ["8-K"], "items": ["2.02"], "filingDate": ["2019-05-01"]}
            return {"filings": {"recent": {"form": ["8-K"], "items": ["2.02"], "filingDate": ["2024-04-25"]},
                                "files": [{"name": "CIK0000000042-submissions-001.json",
                                           "filingFrom": "2015-01-01", "filingTo": "2019-12-31"},
                                          {"name": "CIK0000000042-submissions-000.json",
                                           "filingFrom": "2001-01-01", "filingTo": "2010-12-31"}]}}

    c = FakeClient()
    out = sec.load_all([42], tmp_path, start="2016-01-01", client=c)
    assert out[42]["earnings"] == ["2019-05-01", "2024-04-25"]
    assert not any("000.json" in u for u in c.urls)       # too old, not fetched
    assert len(out[42]["facts"]) > 0
    c2 = FakeClient()
    out2 = sec.load_all([42], tmp_path, start="2016-01-01", client=c2)
    assert c2.urls == []                                   # all from cache
    assert out2[42]["earnings"] == out[42]["earnings"]
    idx = json.loads((tmp_path / "sec" / "index.json").read_text())
    idx["subs"]["42"] = "2000-01-01T00:00:00+00:00"         # make the filing list stale
    (tmp_path / "sec" / "index.json").write_text(json.dumps(idx))
    c3 = FakeClient()
    sec.load_all([42], tmp_path, start="2016-01-01", client=c3)
    assert len(c3.urls) == 1 and "submissions/CIK" in c3.urls[0]   # old pages not fetched again


def test_sector_rank_and_coverage_filter():
    close, volume, uni = __import__("stock_agent.data", fromlist=["x"]).demo_prices(n_tickers=40, years=7, seed=2)
    stocks = close.drop(columns="SPY")
    dates = model.sample_dates(stocks.index)
    sectors = uni.set_index("ticker")["sector"]
    good = pd.DataFrame(np.random.default_rng(0).normal(size=(len(dates), 40)), index=dates, columns=stocks.columns)
    sparse = good.copy()
    sparse.iloc[:-2] = np.nan  # almost no history
    panel = model.build_panel(stocks, volume[stocks.columns], sectors, close["SPY"],
                              extra={"ey": good, "sue": sparse}, sector_neutral={"ey"})
    assert "ey" in panel.features and "sue" not in panel.features
    last = panel.data[panel.data["k"] == panel.data["k"].max()]
    for s, grp in last.groupby(sectors.reindex(last.index.get_level_values("ticker")).to_numpy()):
        if len(grp) >= 5:
            assert grp["ey"].max() == pytest.approx(0.5)   # ranked within its own sector

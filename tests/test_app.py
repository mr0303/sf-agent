"""Tests for the ask-a-stock app. Uses demo data, no internet."""
import math

import pandas as pd
import pytest

from stock_agent import app_logic as al

KNOWN = pd.DataFrame(
    {"name": ["NVIDIA Corporation", "Apple Inc.", "Best Buy Co., Inc.", "Target Corporation",
              "Alphabet Inc. (Class A)", "Amazon", "ServiceNow", "Lowe's Companies",
              "American Express", "American Electric Power", "Eli Lilly and Company", "Microsoft"]},
    index=["NVDA", "AAPL", "BBY", "TGT", "GOOGL", "AMZN", "NOW", "LOW", "AXP", "AEP", "LLY", "MSFT"])


@pytest.mark.parametrize("text, tickers, window", [
    ("How will Nvidia do over the next 2 weeks?", ["NVDA"], "2 weeks"),
    ("what's the target price for AAPL in a month", ["AAPL"], "1 month"),
    ("compare google and amazon 3 weeks", ["GOOGL", "AMZN"], "3 weeks"),
    ("is it low risk to buy nvda", ["NVDA"], None),
    ("$NOW next week", ["NOW"], "1 week"),
    ("american express outlook", ["AXP"], None),
    ("eli lilly 1 mo", ["LLY"], "1 month"),
    ("Best stock to buy now?", [], None),
    ("how is the market this week", ["SPY"], "1 week"),
    ("AAPL next quarter", ["AAPL"], "3 months"),
    ("nvda over 2 months", ["NVDA"], "2 months"),
    ("msft 90 days", ["MSFT"], "3 months"),
])
def test_parse_question(text, tickers, window):
    q = al.parse_question(text, KNOWN)
    assert q.tickers == tickers
    assert q.window == window


def test_unknown_ticker_is_reported():
    q = al.parse_question("show PLTR please", KNOWN)
    assert q.tickers == [] and q.unknown == ["PLTR"]


def test_forecast_path_matches_the_1_month_forecast():
    row = pd.Series({"price": 100.0, "exp_price": 103.0, "low": 92.0, "high": 115.0, "p_up": 0.6})
    p = al.forecast_path(row, pd.Timestamp("2026-12-01"), 21)
    assert p.mid[0] == pytest.approx(100) and p.mid[-1] == pytest.approx(103)
    assert p.low[-1] == pytest.approx(92) and p.high[-1] == pytest.approx(115)
    assert p.p_up == 0.6 and len(p.dates) == 22
    short = al.forecast_path(row, pd.Timestamp("2026-12-01"), 5)
    assert 100 < short.mid[-1] < 103
    assert short.high[-1] - short.low[-1] < 115 - 92            # narrower range for 1 week
    assert 0.5 < short.p_up < 0.6


def test_forecast_path_goes_through_the_2_and_3_month_forecasts():
    row = pd.Series({"price": 100.0, "exp_price": 102.0, "low": 92.0, "high": 112.0, "p_up": 0.6,
                     "exp_price_2m": 104.0, "low_2m": 88.0, "high_2m": 118.0, "p_up_2m": 0.62,
                     "exp_price_3m": 106.0, "low_3m": 85.0, "high_3m": 125.0, "p_up_3m": 0.65})
    p = al.forecast_path(row, pd.Timestamp("2026-12-01"), 63)
    assert p.mid[21] == pytest.approx(102) and p.mid[42] == pytest.approx(104) and p.mid[63] == pytest.approx(106)
    assert p.low[42] == pytest.approx(88) and p.high[63] == pytest.approx(125)
    assert p.p_up == 0.65 and p.from_model
    mid = al.forecast_path(row, pd.Timestamp("2026-12-01"), 30)
    assert 102 < mid.mid[-1] < 104 and not mid.from_model
    one = al.forecast_path(row.drop([c for c in row.index if c.endswith(("_2m", "_3m"))]),
                           pd.Timestamp("2026-12-01"), 63)
    assert one.mid[21] == pytest.approx(102) and not one.from_model   # stretched from 1 month


def test_app_runs_and_answers(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from stock_agent import pipeline

    pipeline.run(out_dir=tmp_path, demo=True, years=7)
    monkeypatch.setenv("STOCK_APP_DEMO", "1")
    monkeypatch.setenv("STOCK_APP_REPORTS", str(tmp_path))
    at = AppTest.from_file(str(__import__("pathlib").Path(__file__).parents[1] / "app.py"),
                           default_timeout=60).run()
    assert not at.exception
    top = at.sidebar.button[0].label.split(" ")[0]
    at.chat_input[0].set_value(f"How will {top} do over the next 2 weeks?").run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Expected in 2 weeks" in labels and "Past 2 weeks" in labels
    at.segmented_control(key="win_0").set_value("1 week").run()
    assert "Expected in 1 week" in [m.label for m in at.metric]
    at.segmented_control(key="win_0").set_value("3 months").run()
    assert not at.exception
    assert "Expected in 3 months" in [m.label for m in at.metric]
    at.chat_input[0].set_value("ZZZZ").run()
    assert any("ZZZZ" in w.value for w in at.warning)

# Stock agent

A small program that gives a **1-month outlook for every S&P 500 stock**, once a day.

It is a decision aid, not a crystal ball. It is not financial advice. See "Limits" below.

## What you get

After each US trading day (06:37 the next morning, Singapore time) it writes:

- **[`reports/latest.md`](reports/latest.md)** — the daily report. Open it here on GitHub.
- `reports/latest.csv` — all ~500 stocks with their numbers. Opens in Excel.
- `reports/history/` — one small file per day, so the agent can check its own past calls.

The report shows:

1. **Top 20 and bottom 20 stocks** the model expects to do best and worst over the next month.
2. For each: price now, expected price in 1 month, a likely range, and the chance it goes up.
3. **A cross-check from Yahoo Finance**: analyst price target, rating, P/E, next earnings date, latest news.
4. **A back-test**: how the same model did on past data. Read this before trusting the picks.
5. **A live scorecard**: once reports are a month old, how they really turned out.

## How it works, in plain words

1. It downloads about 10 years of daily prices for each stock from Yahoo Finance.
2. For each stock it measures simple things: the 12-month trend, the last month's move, how jumpy the price is, how close it is to its 52-week high, and so on (14 measures).
3. It learns from history which mix of those measures went with beating the average stock over the next month. Two simple models are averaged.
4. It tests itself honestly: learn from the past only, forecast the next year, repeat.
5. It turns today's score into an expected price, a range and a chance of going up. The range size comes from how wrong the model was in the test.

## Data sources

| What | Source |
|---|---|
| Prices, volumes | Yahoo Finance |
| Analyst targets, ratings, P/E, earnings dates, news | Yahoo Finance |
| List of S&P 500 companies | Wikipedia, with a GitHub dataset and a saved copy as backups |
| Interest rates | FRED (Federal Reserve Bank of St. Louis) |

## Running it

**On GitHub (automatic).** The schedule is in `.github/workflows/daily-forecast.yml`. To run it right now: *Actions* tab → *Daily stock forecast* → *Run workflow*. You can type extra tickers there (for example `PLTR,ARM`) to add stocks outside the S&P 500.

**On your own computer.**

```bash
pip install -r requirements.txt

python -m stock_agent run                 # full run, takes a few minutes
python -m stock_agent run --extra PLTR    # also score a stock outside the S&P 500
python -m stock_agent show AAPL NVDA      # look up tickers in the latest forecast
python -m stock_agent run --demo          # quick test on made-up data, no internet
python -m pytest tests                    # run the tests
```

## Limits

- **It will often be wrong.** Most of a stock's 1-month move is noise. A good model of this kind is right a little more often than a coin flip, not most of the time.
- **Price history only.** The model does not read news, earnings or the economy. Those are shown beside the picks so you can judge them yourself.
- **The back-test flatters the model a bit.** It uses today's list of S&P 500 companies for past years, so companies that fell out of the index are missing.
- **No trading costs or taxes** are counted.
- **Yahoo Finance is a free, unofficial feed.** It can change or block requests without notice. If a run gets too little data, it stops instead of publishing a half-empty report.

## Files

```
stock_agent/
  universe.py   which stocks to cover
  data.py       downloads from Yahoo Finance and FRED
  model.py      measures, model, back-test, forecast
  report.py     writes the report
  pipeline.py   runs everything in order
tests/          tests on made-up data
.github/workflows/
  daily-forecast.yml   the weekday schedule
  ci.yml               tests plus a small live Yahoo check on pull requests
```

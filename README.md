# Stock agent

Two parts:

1. **A daily forecast** of every S&P 500 stock for 1, 2 and 3 months ahead, using prices, company filings and earnings results.
2. **An ask-a-stock app.** Type a question like *"How will Nvidia do over the next 2 weeks?"* and get a chart of the real price for that past period plus the forecast for the same period ahead.

It is a decision aid, not a crystal ball. It is not financial advice. See "Limits" below.

## The ask-a-stock app

- Type a ticker (`NVDA`), a company name (`Nvidia`), or a full question.
- Pick a time: **1, 2 or 3 weeks, or 1, 2 or 3 months**. You can also say it in the question ("in 2 weeks", "next quarter").
- The chart shows:
  - **Blue line**: the real price over the past period you picked.
  - **Orange dashed line**: the forecast for the same period ahead.
  - **Shaded area**: the likely range. In the back-test, the price ended inside it about 8 times in 10.
- Under the chart: price now, past change vs the S&P 500, expected price, chance it goes up. Open "Why, and key facts" for the model's reasons, P/E, sales growth, last earnings, analyst target and news.
- Ask about up to 3 stocks at once ("Compare Google and Microsoft, 1 week").
- Stocks outside the S&P 500 still get a price chart and a range based on how much they usually move, but no model forecast.
- You can put a question in the link: `...?q=NVDA 2 weeks`. Handy for bookmarks.

There are separate model forecasts for 1, 2 and 3 months. For 1 to 3 weeks, the app scales the 1-month forecast down, so treat shorter periods as rough.

### Run it on your computer

```bash
git pull                       # get today's forecast
pip install -r requirements.txt
streamlit run app.py           # opens in your browser
```

### Host it free, so it works on your phone

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** and pick this repo, branch `main`, file `app.py`.
3. Allow access to private repos when asked.
4. In the app's sharing settings, choose who may open it.

The app reads `reports/latest.csv` from this repo. The daily run updates that file, and Streamlit picks up the change by itself.

### Cisco AI Defense safety check

Every question typed into the app is first checked by [Cisco AI Defense](https://developer.cisco.com/docs/ai-defense-inspection/). It checks the question against the rules in your AI Defense policy (for example prompt injection, personal data, harmful content).

- **Flagged:** the app does not answer, and says why in plain words. Questions with personal data are hidden from the chat.
- **AI Defense not answering:** the app answers anyway and shows a notice.
- The sidebar shows whether the check is on.

To turn it on, add your key to the app's secrets (Streamlit: app menu → **Settings** → **Secrets**):

```toml
AI_DEFENSE_API_KEY = "your-key"
AI_DEFENSE_REGION = "apj"            # Asia-Pacific; or "us", "eu"
```

**Rules come from your AI Defense policy.** Attach a policy to the app's connection in the AI Defense dashboard; the app sends no rules of its own. The policy's action decides: *Block* blocks the question; a flagged question the policy allows is answered with a note. Blocks show in AI Defense under **AI Events**.

Optional: `AI_DEFENSE_URL` (full base URL, overrides the region), `AI_DEFENSE_TIMEOUT` (seconds, default 5), `AI_DEFENSE_RULES` (only for a connection with **no** policy: comma-separated rule names, or `default` for Prompt Injection, PII, PCI, PHI, Harassment, Hate Speech, Profanity, Violence & Public Safety Threats, Sexual Content & Exploitation, Toxicity).

## The daily forecast

After each US trading day (06:37 the next morning, Singapore time; backup runs at 09:13 and 11:47 if GitHub skips it) it writes:

- **[`reports/latest.md`](reports/latest.md)**: the daily report. Open it here on GitHub.
- `reports/latest.csv`: all ~500 stocks with their numbers. Opens in Excel. The app uses this file.
- `reports/history/`: one small file per day, so the agent can check its own past calls.

The report shows:

1. **Top 20 and bottom 20 stocks** the model expects to do best and worst over the next month, plus a **top 20 for the next 3 months**.
2. For each: price now, expected price in 1 month, a likely range, the chance it goes up.
3. **Fundamentals and earnings** for the top 10: P/E, sales growth, margins, last earnings reaction, beat or miss vs analysts.
4. **A back-test** for each horizon (1, 2, 3 months), comparing "prices only" with "prices + fundamentals + earnings", and a table of which inputs mattered.
5. **A live scorecard**: once reports are a month old, how they really turned out.

## How it works, in plain words

1. It downloads about 10 years of daily prices for each stock from Yahoo Finance.
2. It reads each company's quarterly filings from the SEC: sales, profit, cash flow, assets, equity, share count, and the dates of earnings releases.
3. It gets analyst EPS estimates vs actual results from Yahoo Finance.
4. From these it builds 26 measures, in three groups:
   - **Price**: trends, recent moves, how jumpy the stock is, distance from its 52-week high, and so on.
   - **Fundamentals**: cheap or expensive vs profit, sales, book value and cash flow; return on equity; gross profit; sales and asset growth; profit not backed by cash. Compared within each sector, so banks are compared with banks.
   - **Earnings**: profit vs the same quarter last year, the stock's move around its last earnings release, beat or miss vs analysts.
5. It learns from history which mix of those measures went with beating the average stock. It does this three times: for 1, 2 and 3 months ahead, each a separate model.
6. It tests itself honestly: learn from the past only, forecast the next year, repeat. A filed number is only used from the day after it was filed, so the test never sees the future.
7. It turns today's score into an expected price, a range and a chance of going up.

## Data sources

| What | Source |
|---|---|
| Prices, volumes, stock splits | Yahoo Finance |
| Analyst EPS estimates vs actuals, analyst targets, ratings, news | Yahoo Finance |
| Sales, profit, cash flow, assets, equity, share counts (10-Q, 10-K) | SEC EDGAR |
| Earnings release dates (8-K, item 2.02) | SEC EDGAR |
| List of S&P 500 companies | Wikipedia, with a GitHub dataset and a saved copy as backups |
| Interest rates | FRED (Federal Reserve Bank of St. Louis) |

SEC asks programs to give a contact. Add a repo secret named `SEC_USER_AGENT` with your name and email (Settings → Secrets and variables → Actions), for example `Jane Tan jane@example.com`. Without it, a generic contact is used.

Filings are cached between runs (in `.cache/`), so daily runs only download what changed.

## Running the forecast yourself

**On GitHub (automatic).** The schedule is in `.github/workflows/daily-forecast.yml`. To run it now: *Actions* tab → *Daily stock forecast* → *Run workflow*. You can add tickers outside the S&P 500 there, for example `PLTR,ARM`.

**On your computer.**

```bash
python -m stock_agent run                    # full run, about 10 minutes the first time
python -m stock_agent run --extra PLTR       # also score a stock outside the S&P 500
python -m stock_agent run --no-fundamentals  # prices only
python -m stock_agent show AAPL NVDA         # look up tickers in the latest forecast
python -m stock_agent run --demo             # quick test on made-up data, no internet
python -m pytest tests                       # run the tests
```

## Limits

- **It will often be wrong.** Most of a stock's 1-month move is noise. A good model of this kind is right a little more often than a coin flip, not most of the time.
- **Check the back-test in each report.** It tells you whether the fundamentals actually helped, and which inputs mattered.
- **No news or economy reading.** News is shown next to the picks so you can judge it yourself.
- **The back-test flatters the model a bit.** It uses today's list of S&P 500 companies for past years, so companies that fell out of the index are missing.
- **No trading costs or taxes** are counted.
- **Yahoo Finance is a free, unofficial feed.** It can change or block requests without notice. If a run gets too little price data, it stops instead of publishing a half-empty report. If SEC or Yahoo earnings data is missing, the run continues with what it has.

## Files

```
app.py              the ask-a-stock app
stock_agent/
  universe.py       which stocks to cover
  data.py           downloads from Yahoo Finance and FRED
  sec.py            downloads SEC filings and earnings release dates
  fundamentals.py   turns filings and earnings into model inputs, point in time
  model.py          measures, model, back-test, forecast
  report.py         writes the report
  pipeline.py       runs everything in order
  app_logic.py      question parsing and forecast paths for the app
tests/              tests on made-up data
.github/workflows/
  daily-forecast.yml   the weekday schedule
  ci.yml               tests plus a full live run on pull requests
```

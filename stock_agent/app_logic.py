"""Logic behind the ask-a-stock app (no UI code here, so it can be tested).

- Understand a question: which stock, and how far ahead / back.
- Turn the daily 1-month forecast into a day-by-day path for 1 to 4 weeks.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import HORIZON, HORIZONS

# window choices shown in the app: label -> trading days
WINDOWS = {"1 week": 5, "2 weeks": 10, "3 weeks": 15, "1 month": 21, "2 months": 42, "3 months": 63}
SHORT = {"1 week": "1W", "2 weeks": "2W", "3 weeks": "3W", "1 month": "1M", "2 months": "2M", "3 months": "3M"}
DEFAULT_WINDOW = "1 month"
MAX_DAYS = max(WINDOWS.values())

# common names that are not the start of the company's official name
ALIASES = {
    "google": "GOOGL", "alphabet": "GOOGL", "facebook": "META", "berkshire": "BRK-B",
    "jpmorgan": "JPM", "jp morgan": "JPM", "coke": "KO", "coca cola": "KO", "coca-cola": "KO",
    "pepsi": "PEP", "walmart": "WMT", "exxon": "XOM", "chevron": "CVX", "disney": "DIS",
    "goldman": "GS", "morgan stanley": "MS", "mcdonalds": "MCD", "mcdonald's": "MCD",
    "home depot": "HD", "costco": "COST", "netflix": "NFLX", "tesla": "TSLA",
    "microsoft": "MSFT", "amazon": "AMZN", "apple": "AAPL", "nvidia": "NVDA",
    "broadcom": "AVGO", "salesforce": "CRM", "cisco": "CSCO", "intel": "INTC", "amd": "AMD",
    "palantir": "PLTR", "starbucks": "SBUX", "nike": "NKE", "boeing": "BA", "visa": "V",
    "mastercard": "MA", "s&p 500": "SPY", "s&p": "SPY", "sp500": "SPY", "the market": "SPY",
}
# words that look like tickers in a sentence but rarely are
STOP = {"I", "A", "AN", "THE", "IS", "IT", "ON", "IN", "OF", "TO", "DO", "BE", "AT", "BY",
        "OR", "AND", "FOR", "NOW", "ALL", "ARE", "CAN", "HOW", "WHAT", "WILL", "NEXT", "PAST",
        "LAST", "WEEK", "WEEKS", "MONTH", "DAY", "DAYS", "UP", "GO", "SO", "ME", "MY", "AM",
        "US", "VS", "BUY", "SELL", "HOLD", "PRICE", "STOCK", "SHOW", "TELL", "ABOUT", "DOES",
        "SHOULD", "WOULD", "COULD", "GOOD", "BAD", "OK", "ANY", "NEW", "AI", "CEO", "EPS", "PE"}
# everyday words that also start a company name: only the full name counts for these
COMMON_FIRST = {"best", "target", "live", "equity", "first", "public", "global", "general", "news",
                "match", "fair", "ball", "booking", "progressive", "align", "super", "quest",
                "pool", "host", "united", "american", "southern", "republic", "waste", "dollar",
                "home", "digital", "state", "principal", "universal", "intuitive", "enterprise",
                "advanced", "applied", "block", "carrier", "steel", "union", "regions",
                "northern", "constellation", "federal", "cost", "fast", "ford"}
# lower-case words that are also tickers; ignored unless typed in capitals or with $
COMMON_LOWER = {w.lower() for w in STOP} | {"low", "key", "has", "cat", "big", "see", "cost", "fast",
                                            "ice", "dash", "well", "peg", "hum", "ben", "max", "pay",
                                            "dow", "bio", "site", "tech", "one", "ever", "very"}
SUFFIXES = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|plc|ltd|limited|holdings?|group|"
    r"the|class [a-c]|n\.?v|s\.?a|lp|llc|platforms|technologies|international)\b\.?", re.I)

NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "next": 1, "couple of": 2, "few": 3}


@dataclass
class Question:
    tickers: list[str]
    window: str | None      # one of WINDOWS, or None if the question did not say
    unknown: list[str]      # words that looked like tickers but are not in the forecast


def _clean_name(name: str) -> str:
    s = SUFFIXES.sub(" ", str(name).lower())
    s = re.sub(r"[^a-z0-9&' ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"(\s+(and|&))+$", "", s).strip()


def name_index(names: pd.Series) -> dict[str, str]:
    """Phrase -> ticker. Full cleaned names always; first word only if unique and long."""
    idx: dict[str, str] = {}
    first: dict[str, list[str]] = {}
    two: dict[str, list[str]] = {}
    for t, n in names.items():
        clean = _clean_name(n)
        if not clean:
            continue
        words = clean.split()
        if len(words) > 1 or words[0] not in COMMON_FIRST:
            idx.setdefault(clean, t)
        first.setdefault(words[0], []).append(t)
        if len(words) > 1:
            two.setdefault(" ".join(words[:2]), []).append(t)
    for w, ts in two.items():
        if len(set(ts)) == 1:
            idx.setdefault(w, ts[0])
    for w, ts in first.items():
        if len(set(ts)) == 1 and len(w) >= 4 and w not in COMMON_FIRST:
            idx.setdefault(w, ts[0])
    return idx


def parse_window(text: str) -> str | None:
    t = text.lower()
    if re.search(r"\b(next|this|a|one)\s+quarter\b|\bquarterly\b", t):
        return "3 months"
    m = (re.search(r"\b(\d+)\s*-?\s*(trading\s+)?(days?|d|weeks?|wks?|w|months?|mos?|mths?)\b", t)
         or re.search(r"\b(a|an|one|two|three|four|five|six|seven|eight|nine|ten|next|couple of|few)"
                      r"[\s-]+(trading\s+)?(days?|weeks?|months?)\b", t))
    if not m:
        if re.search(r"\b(this|next)\s+week\b|\bweekly\b", t):
            return "1 week"
        if re.search(r"\b(this|next)\s+month\b|\bmonthly\b", t):
            return "1 month"
        if re.search(r"\b(next|this|a|one)\s+quarter\b|\bquarterly\b|\b3\s*-?\s*months?\b", t):
            return "3 months"
        return None
    raw, trading, unit = m.group(1), m.group(2), m.group(3)
    n = int(raw) if raw.isdigit() else NUM_WORDS.get(raw, 1)
    if unit.startswith(("mo", "mth")):
        days = 21 * n
    elif unit.startswith("w"):
        days = 5 * n
    else:
        days = n if trading else n * 5 / 7
    days = min(max(days, 5), MAX_DAYS)
    return min(WINDOWS, key=lambda k: abs(WINDOWS[k] - days))


def parse_question(text: str, known: pd.DataFrame) -> Question:
    """known: the forecast table (index = ticker, column 'name')."""
    text = text or ""
    tickers: list[str] = []
    unknown: list[str] = []
    tset = set(known.index)

    def add(t):
        if t not in tickers:
            tickers.append(t)

    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    for phrase, t in sorted(ALIASES.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", low):
            add(t)
    names = name_index(known["name"]) if "name" in known else {}
    for phrase, t in sorted(names.items(), key=lambda kv: -len(kv[0])):
        if len(phrase) >= 3 and re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", low):
            add(t)

    for tok in re.findall(r"\$?[A-Za-z][A-Za-z0-9.\-]{0,7}", text):
        dollar = tok.startswith("$")
        tok = tok.lstrip("$")
        cand = tok.upper().replace(".", "-")
        if not (dollar or tok.isupper()):
            # lower-case: only a known ticker that is not an everyday word (e.g. "nvda")
            if len(tok) >= 3 and cand in tset and tok.lower() not in COMMON_LOWER:
                add(cand)
            continue
        if cand in STOP and not dollar:
            continue
        if cand in tset:
            add(cand)
        elif (len(cand) <= 5 or dollar) and cand.replace("-", "").isalpha():
            if cand not in tickers and cand not in unknown:
                unknown.append(cand)
    return Question(tickers=tickers, window=parse_window(text), unknown=unknown)


# --------------------------------------------------------------------------
# Forecast path
# --------------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


@dataclass
class Path:
    dates: pd.DatetimeIndex
    mid: np.ndarray
    low: np.ndarray
    high: np.ndarray
    p_up: float
    exp_return: float
    from_model: bool = False        # True when this length has its own model forecast
    horizons: list | None = None    # model horizons (trading days) available for this stock


def _anchors(row: pd.Series) -> list[tuple[int, float, float, float, float]]:
    """(trading days, middle, low offset, high offset, chance up) for each model horizon,
    in log terms relative to today's price. Horizons missing from the row are skipped."""
    p0 = float(row["price"])
    out = []
    for sfx, h in HORIZONS.items():
        cols = [f"exp_price{sfx}", f"low{sfx}", f"high{sfx}"]
        if not all(c in row.index and pd.notna(row[c]) and float(row[c]) > 0 for c in cols):
            continue
        mu = math.log(float(row[cols[0]]) / p0)
        out.append((h, mu, math.log(float(row[cols[1]]) / p0) - mu,
                    math.log(float(row[cols[2]]) / p0) - mu,
                    float(row[f"p_up{sfx}"]) if pd.notna(row.get(f"p_up{sfx}")) else float("nan")))
    return out


def forecast_path(row: pd.Series, as_of: pd.Timestamp, days: int) -> Path:
    """Day-by-day path from the model forecasts for 1, 2 and 3 months.

    Up to 1 month: the middle guess grows in step with time and the range
    widens with the square root of time (how random moves add up).
    Between 1, 2 and 3 months: straight lines between the model forecasts.
    If a longer forecast is missing, the last one is stretched the same way.
    """
    p0 = float(row["price"])
    anchors = _anchors(row)
    h1, mu1, lo1, hi1, _ = anchors[0]
    hs = np.arange(0, days + 1, dtype=float)
    mu = np.empty_like(hs)
    lo = np.empty_like(hs)
    hi = np.empty_like(hs)
    for i, h in enumerate(hs):
        if h <= h1:
            f = h / h1
            mu[i], lo[i], hi[i] = mu1 * f, lo1 * math.sqrt(f), hi1 * math.sqrt(f)
            continue
        prev = max((a for a in anchors if a[0] <= h), key=lambda a: a[0])
        nxt = [a for a in anchors if a[0] >= h]
        if nxt:
            b = min(nxt, key=lambda a: a[0])
            w = 0.0 if b[0] == prev[0] else (h - prev[0]) / (b[0] - prev[0])
            mu[i] = prev[1] + w * (b[1] - prev[1])
            lo[i] = prev[2] + w * (b[2] - prev[2])
            hi[i] = prev[3] + w * (b[3] - prev[3])
        else:  # beyond the longest forecast we have
            f = h / prev[0]
            mu[i], lo[i], hi[i] = prev[1] * f, prev[2] * math.sqrt(f), prev[3] * math.sqrt(f)
    mid = p0 * np.exp(mu)
    low = p0 * np.exp(mu + lo)
    high = p0 * np.exp(mu + hi)
    dates = pd.bdate_range(pd.Timestamp(as_of), periods=days + 1)
    exact = [a for a in anchors if a[0] == days and not math.isnan(a[4])]
    if exact:
        p_up = exact[0][4]
    else:
        sigma = (hi[-1] - lo[-1]) / (2 * 1.2816)
        p_up = _norm_cdf(mu[-1] / sigma) if sigma > 0 else 0.5
    return Path(dates, mid, low, high, p_up, float(mid[-1] / p0 - 1),
                from_model=bool(exact), horizons=[a[0] for a in anchors])


def volatility_path(history: pd.Series, days: int) -> Path:
    """For stocks with no model forecast: no direction, range from recent jumpiness."""
    h = history.dropna()
    p0 = float(h.iloc[-1])
    vol = float(np.log(h).diff().tail(60).std())
    if not np.isfinite(vol) or vol <= 0:
        vol = 0.02
    t = np.arange(0, days + 1, dtype=float)
    band = 1.2816 * vol * np.sqrt(t)
    mid = np.full(len(t), p0)
    return Path(pd.bdate_range(h.index[-1], periods=days + 1), mid, p0 * np.exp(-band),
                p0 * np.exp(band), 0.5, 0.0)


def past_change(history: pd.Series, days: int) -> float | None:
    h = history.dropna()
    if len(h) <= days:
        return None
    return float(h.iloc[-1] / h.iloc[-1 - days] - 1)

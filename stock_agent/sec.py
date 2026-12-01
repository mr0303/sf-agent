"""SEC EDGAR: official company filings (free).

Two things come from here:

1. Financial statements ("company facts" from 10-Q and 10-K filings):
   sales, profit, gross profit, operating cash flow, assets, equity and
   share count. Every number carries the date it was filed, so the
   back-test only ever uses numbers that were public at the time.
2. Earnings announcement dates: 8-K filings with item 2.02
   ("Results of Operations and Financial Condition").

SEC asks programs to say who they are. Set SEC_USER_AGENT to
"Your Name your@email.com" (for example as a GitHub secret).
SEC allows at most 10 requests a second; this module stays below that.

Downloads are cached in a folder, so daily runs only fetch what changed.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from .universe import to_yahoo

log = logging.getLogger(__name__)

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
DEFAULT_UA = "stock-agent research script mr0303@users.noreply.github.com"

# Only numbers from periodic reports (not press releases or prospectuses).
FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT", "10-QT",
         "20-F", "20-F/A", "40-F", "40-F/A"}

# Our name -> XBRL tags, best first. Companies switch tags over time
# (for example the 2018 revenue rule change), so several are tried.
DURATION = {
    "rev": [("us-gaap", "Revenues"),
            ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
            ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
            ("us-gaap", "SalesRevenueNet"),
            ("us-gaap", "RevenuesNetOfInterestExpense")],
    "ni": [("us-gaap", "NetIncomeLoss"),
           ("us-gaap", "ProfitLoss"),
           ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic")],
    "gp": [("us-gaap", "GrossProfit")],
    "cogs": [("us-gaap", "CostOfRevenue"),
             ("us-gaap", "CostOfGoodsAndServicesSold"),
             ("us-gaap", "CostOfGoodsSold")],
    "ocf": [("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
            ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")],
}
INSTANT = {
    "assets": [("us-gaap", "Assets")],
    "equity": [("us-gaap", "StockholdersEquity"),
               ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")],
}
SHARES = [("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
          ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
          ("dei", "EntityCommonStockSharesOutstanding")]

FACT_COLS = ["concept", "prio", "start", "end", "val", "filed"]


# --------------------------------------------------------------------------
# HTTP client with a rate limit
# --------------------------------------------------------------------------
class Client:
    def __init__(self, user_agent: str | None = None, per_second: float = 8.0):
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=8))
        ua = user_agent or os.environ.get("SEC_USER_AGENT", "").strip()
        if not ua:
            log.warning("SEC_USER_AGENT is not set. SEC usually refuses requests without a real "
                        "name and email, e.g. 'Jane Tan jane@example.com'. Company filings may be missing.")
            ua = DEFAULT_UA
        self.session.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
        self.gap = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_slot = 0.0
        self.warned = False

    def _warn_once(self, url: str, r) -> None:
        if not self.warned:
            self.warned = True
            body = " ".join(r.text[:300].split())
            log.warning("SEC answered HTTP %s for %s (User-Agent: %r): %s",
                        r.status_code, url, self.session.headers.get("User-Agent"), body)

    def _wait_turn(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.gap
        if slot > now:
            time.sleep(slot - now)

    def get_json(self, url: str):
        """Parsed JSON, or None if the page does not exist."""
        last = None
        for attempt in range(4):
            self._wait_turn()
            try:
                r = self.session.get(url, timeout=60)
            except requests.RequestException as exc:
                last = exc
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 404:
                return None
            if r.status_code in (403, 429, 500, 502, 503, 504):
                self._warn_once(url, r)
                last = RuntimeError(f"HTTP {r.status_code} from SEC for {url}")
                if r.status_code == 403 and attempt >= 1:
                    break  # blocked: retrying will not help
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"SEC request failed: {last}")


def ticker_map(client: Client | None = None) -> dict[str, int]:
    """Ticker -> SEC company number (CIK), for stocks outside the S&P 500 list."""
    doc = (client or Client()).get_json(TICKERS_URL) or {}
    return {to_yahoo(v["ticker"]): int(v["cik_str"]) for v in doc.values()}


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def extract_facts(doc: dict) -> pd.DataFrame:
    """Keep only the numbers we use, one value per period.

    For each period: the best tag available, and the FIRST time it was
    filed (later restatements are ignored, as nobody knew them then).
    """
    facts = (doc or {}).get("facts", {})
    rows = []

    def pull(concept, tags, unit):
        for prio, (ns, tag) in enumerate(tags):
            for item in facts.get(ns, {}).get(tag, {}).get("units", {}).get(unit, []):
                if item.get("form") not in FORMS or item.get("val") is None:
                    continue
                rows.append((concept, prio, item.get("start"), item.get("end"),
                             float(item["val"]), item.get("filed")))

    for concept, tags in DURATION.items():
        pull(concept, tags, "USD")
    for concept, tags in INSTANT.items():
        pull(concept, tags, "USD")
    pull("shares", SHARES, "shares")

    df = pd.DataFrame(rows, columns=FACT_COLS)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce").astype("datetime64[ns]")
    df = df.dropna(subset=["end", "filed"])
    df = df.sort_values(["concept", "prio", "filed"])
    df = df.drop_duplicates(["concept", "start", "end"], keep="first")
    return df.reset_index(drop=True)


def earnings_dates_from(block: dict) -> list[str]:
    """Dates of 8-K filings with item 2.02 (quarterly results)."""
    out = []
    forms = block.get("form", []) or []
    items = block.get("items", []) or [""] * len(forms)
    dates = block.get("filingDate", []) or []
    for form, item, date in zip(forms, items, dates):
        if form == "8-K" and "2.02" in [x.strip() for x in str(item).split(",")]:
            out.append(date)
    return out


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------
def _read_index(path: Path) -> dict:
    try:
        idx = json.loads(path.read_text())
    except Exception:
        idx = {}
    for k in ("facts", "subs", "old_done"):
        idx.setdefault(k, {})
    return idx


def _fresh(stamp: str | None, max_days: float) -> bool:
    if not stamp:
        return False
    age = pd.Timestamp.now(tz="UTC") - pd.Timestamp(stamp)
    return age < pd.Timedelta(days=max_days)


def read_facts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce").astype("datetime64[ns]")
    return df


def _read_dates(path: Path) -> list[str]:
    if not path.exists():
        return []
    return pd.read_csv(path)["date"].astype(str).tolist()


# --------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------
def load_all(
    ciks: list[int], cache_dir: str | Path, start: str,
    facts_days: float = 3, subs_days: float = 0.75, workers: int = 4,
    client: Client | None = None,
) -> dict[int, dict]:
    """For each company: {"facts": DataFrame, "earnings": [dates]}.

    Uses the cache when it is fresh. Stops early if SEC refuses most requests.
    """
    root = Path(cache_dir) / "sec"
    (root / "facts").mkdir(parents=True, exist_ok=True)
    (root / "earnings").mkdir(parents=True, exist_ok=True)
    index_path = root / "index.json"
    index = _read_index(index_path)
    client = client or Client()
    stop = threading.Event()
    now = pd.Timestamp.now(tz="UTC").isoformat()

    def one(cik: int):
        key = str(cik)
        res = {"facts": None, "earnings": [], "stamp": {}, "errors": 0, "requests": 0}
        if stop.is_set():
            return cik, res
        fpath = root / "facts" / f"{cik}.csv.gz"
        if fpath.exists() and _fresh(index["facts"].get(key), facts_days):
            res["facts"] = read_facts(fpath)
        else:
            res["requests"] += 1
            try:
                doc = client.get_json(FACTS_URL.format(cik=cik))
                facts = extract_facts(doc) if doc else pd.DataFrame(columns=FACT_COLS)
                facts.to_csv(fpath, index=False)
                res["facts"] = facts
                res["stamp"]["facts"] = now
            except Exception as exc:
                res["errors"] += 1
                log.debug("SEC facts %s: %s", cik, exc)
                if fpath.exists():
                    res["facts"] = read_facts(fpath)

        epath = root / "earnings" / f"{cik}.csv"
        dates = set(_read_dates(epath))
        if epath.exists() and _fresh(index["subs"].get(key), subs_days):
            res["earnings"] = sorted(dates)
            return cik, res
        res["requests"] += 1
        try:
            doc = client.get_json(SUBS_URL.format(cik=cik)) or {}
            filings = doc.get("filings", {})
            dates |= set(earnings_dates_from(filings.get("recent", {})))
            if not index["old_done"].get(key):
                for page in filings.get("files", []):
                    if str(page.get("filingTo", "9999")) < start:
                        continue
                    res["requests"] += 1
                    older = client.get_json(SUBS_PAGE_URL.format(name=page["name"]))
                    if older:
                        dates |= set(earnings_dates_from(older))
                res["stamp"]["old_done"] = True
            pd.DataFrame({"date": sorted(dates)}).to_csv(epath, index=False)
            res["stamp"]["subs"] = now
        except Exception as exc:
            res["errors"] += 1
            log.debug("SEC filings list %s: %s", cik, exc)
        res["earnings"] = sorted(dates)
        return cik, res

    out: dict[int, dict] = {}
    asked = failed = done = 0
    ciks = list(dict.fromkeys(int(c) for c in ciks))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, c) for c in ciks]
        for fut in as_completed(futures):
            cik, res = fut.result()
            done += 1
            key = str(cik)
            for k, v in res["stamp"].items():
                index[k][key] = v
            asked += res["requests"]
            failed += res["errors"]
            if asked >= 20 and failed / asked > 0.8 and not stop.is_set():
                log.warning("SEC is refusing most requests (%d of %d failed). "
                            "Skipping the rest; using cached data where there is any.",
                            failed, asked)
                stop.set()
            out[cik] = {"facts": res["facts"], "earnings": res["earnings"]}
            if done % 100 == 0:
                log.info("SEC filings: %d / %d companies", done, len(ciks))

    index_path.write_text(json.dumps(index))
    have = sum(1 for v in out.values() if v["facts"] is not None and len(v["facts"]))
    log.info("SEC filings: data for %d of %d companies (%d web requests, %d failed)",
             have, len(ciks), asked, failed)
    return out

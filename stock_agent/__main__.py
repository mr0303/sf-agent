"""Command line.

  python -m stock_agent run                 full daily run, writes reports/latest.md
  python -m stock_agent run --extra PLTR    also score a stock outside the S&P 500
  python -m stock_agent show AAPL NVDA      look up tickers in the latest forecast
  python -m stock_agent run --demo          test run on made-up data, no internet
"""
from __future__ import annotations

import argparse
import logging
import sys

from . import pipeline


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="stock_agent", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="download data, test the model, write the report")
    r.add_argument("--out", default=None, help="output folder (default: reports)")
    r.add_argument("--years", type=float, default=10, help="years of price history (default 10)")
    r.add_argument("--top", type=int, default=20, help="how many top / bottom picks to show")
    r.add_argument("--limit", type=int, default=None, help="only the first N stocks (quick test)")
    r.add_argument("--extra", default="", help="extra tickers to add, comma separated")
    r.add_argument("--demo", action="store_true", help="use made-up data, no internet needed")
    r.add_argument("--no-enrich", action="store_true", help="skip analyst targets and news")
    r.add_argument("--no-fundamentals", action="store_true",
                   help="prices only (skip SEC filings and earnings data)")
    r.add_argument("--cache", default=".cache", help="folder for downloaded filings (default .cache)")

    s = sub.add_parser("show", help="look up tickers in the latest forecast")
    s.add_argument("tickers", nargs="+")
    s.add_argument("--out", default="reports")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    if args.cmd == "show":
        print(pipeline.show(args.tickers, args.out))
        return 0

    out = args.out or ("reports_demo" if args.demo else "reports")
    try:
        res = pipeline.run(
            out_dir=out, years=args.years, top_n=args.top, limit=args.limit,
            extra_tickers=[t for t in args.extra.split(",") if t.strip()],
            demo=args.demo, enrich=not args.no_enrich,
            use_fundamentals=not args.no_fundamentals, cache_dir=args.cache,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Done. Report: {res['paths']['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

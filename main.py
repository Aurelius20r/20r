"""
Aurelius data module.

Usage from a notebook or script:
    from aurelius_data import get_prices, get_fred, quality_report
    prices = get_prices(["AAPL", "MSFT"], start="2019-01-01")
    print(quality_report(prices))
    macro = get_fred(["DGS10", "FEDFUNDS", "VIXCLS"])

Run directly for a demo:  python aurelius_data.py
"""

from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
LOG_FILE = DATA_DIR / "data_log.txt"


def _log(message: str) -> None:
    with open(LOG_FILE, "a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M} | {message}\n")


def get_prices(tickers, start="2019-01-01", refresh=False) -> pd.DataFrame:
    """Adjusted daily closes. Uses a cached CSV unless refresh=True."""
    tickers = sorted(set(tickers))
    cache = DATA_DIR / f"prices_{abs(hash(tuple(tickers))) % 10**8}_{start}.csv"

    if cache.exists() and not refresh:
        print(f"Loaded cached prices: {cache.name}")
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    prices = raw["Close"].dropna(how="all")
    prices.to_csv(cache)
    _log(f"source=yfinance | tickers={len(tickers)} | start={start} | rows={len(prices)}")
    return prices


def get_fred(series_ids, start="2019-01-01", refresh=False) -> pd.DataFrame:
    """Macro series from FRED's public CSV endpoint (no API key needed).
    Examples: DGS10 (10y yield), FEDFUNDS, VIXCLS, CPIAUCSL, UNRATE."""
    frames = []
    for sid in series_ids:
        cache = DATA_DIR / f"fred_{sid}.csv"
        if cache.exists() and not refresh:
            s = pd.read_csv(cache, index_col=0, parse_dates=True)
        else:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
            s = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")
            s.to_csv(cache)
            _log(f"source=FRED | series={sid} | rows={len(s)}")
        s.columns = [sid]
        frames.append(s)
    macro = pd.concat(frames, axis=1)
    return macro.loc[macro.index >= pd.to_datetime(start)]


def quality_report(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker with the common data problems flagged."""
    returns = prices.pct_change()
    report = pd.DataFrame(index=prices.columns)
    report["first_date"] = [prices[c].first_valid_index() for c in prices.columns]
    report["pct_missing"] = (prices.isna().mean() * 100).round(2)
    report["nonpositive"] = (prices <= 0).sum()
    report["big_moves_25pct"] = (returns.abs() > 0.25).sum()
    # stale = price unchanged for 5+ trading days in a row (possible dead feed)
    stale = (returns == 0).astype(int)
    report["stale_runs_5d"] = (
        stale.rolling(5).sum().eq(5).sum()
    )
    # gaps = calendar gaps over 5 days in the date index
    gap_days = prices.index.to_series().diff().dt.days
    report["index_gaps_over_5d"] = int((gap_days > 5).sum())
    report["flag"] = (
        (report.pct_missing > 5)
        | (report.nonpositive > 0)
        | (report.big_moves_25pct > 0)
        | (report.stale_runs_5d > 0)
    ).map({True: "CHECK", False: "ok"})
    return report


if __name__ == "__main__":
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM",
               "V", "JNJ", "WMT", "PG", "XOM", "UNH", "HD", "KO", "PFE",
               "DIS", "CSCO", "INTC"]
    prices = get_prices(tickers)
    print("\nDATA QUALITY REPORT")
    print(quality_report(prices).to_string())

    macro = get_fred(["DGS10", "FEDFUNDS", "VIXCLS"])
    print("\nLATEST MACRO READINGS")
    print(macro.ffill().tail(1).T.to_string())
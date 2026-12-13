"""Download SPY option chains from Yahoo Finance and save them, unfiltered, to a dated CSV.

Run during US market hours (14:30-21:00 UK time, weekdays): outside them many bids and asks are 0.
The data is delayed and unofficial, so treat it as illustrative.
"""
import os
from datetime import date, datetime

import pandas as pd
import yfinance as yf

TICKER = "SPY"
TARGET_DAYS = [7, 30, 91, 182]   # roughly 1 week, 1 month, 3 months, 6 months
RATE = "^IRX"


def pick_expiries(available, target_days, today):
    """For each target, choose the available expiry closest to that many days away."""
    days_away = {d: (datetime.strptime(d, "%Y-%m-%d").date() - today).days for d in available}
    chosen = []
    for target in target_days:
        best = min(days_away, key=lambda d: abs(days_away[d] - target))
        if best not in chosen:
            chosen.append(best)
    return chosen


def main():
    today = date.today()
    downloaded_at = datetime.now().isoformat(timespec="seconds")
    ticker = yf.Ticker(TICKER)
    irx = yf.Ticker(RATE)

    # Spot price: the most recent close (take it in the same session as the chains)
    spot = ticker.history(period="5d")["Close"].iloc[-1]
    vix = yf.Ticker("^VIX").history(period="5d")["Close"].iloc[-1]
    expiries = pick_expiries(ticker.options, TARGET_DAYS, today)

    risk_free_rate = (irx.history(period="5d")["Close"].iloc[-1])/100

    tables = []
    for expiry in expiries:
        chain = ticker.option_chain(expiry)
        for option_type, table in [("call", chain.calls), ("put", chain.puts)]:
            table = table.copy()
            table["type"] = option_type
            table["expiry"] = expiry
            tables.append(table)

    options = pd.concat(tables, ignore_index=True)
    options["spot"] = spot
    options["downloaded_at"] = downloaded_at
    options["r"] = risk_free_rate
    options["vix"] = vix

    os.makedirs("data", exist_ok=True)
    path = f"data/{TICKER.lower()}_options_{today.isoformat()}.csv"
    options.to_csv(path, index=False)

    print(f"Spot {spot:.2f}; expiries {expiries}")
    print(f"Saved {len(options)} rows to {path}")


if __name__ == "__main__":
    main()
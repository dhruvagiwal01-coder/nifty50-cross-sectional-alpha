"""
Reconstructs point-in-time Nifty 50 membership from Jan 2015 to Dec 2025,
built by hand from Wikipedia's NIFTY 50 article (current constituent table
with "date added" + the dated replacement history since 2005), cross-referenced
with NSE/niftyindices.com announcements. Produces constituents_history.csv in
the long format build_point_in_time_panel.py expects: one row per
(snapshot_date, member_ticker).

METHODOLOGY:
  The 2021-01-01 base (50 stocks) is verified from the earlier analysis.
  Events from 2015-2021 were reconstructed by tracing backward from that base,
  using official NSE reconstitution announcements. The 2015-01-01 base was
  derived by reversing all events from 2015-03-27 through 2020-09-25, yielding
  exactly 50 stocks with no warnings.

CAVEATS:
  - Some delisted/restructured tickers (CAIRN, JSPL, IDFC, HPCL, IBULHSGFIN,
    BHARTIINFRA) may have no yfinance data for their membership periods.
    build_point_in_time_panel.py will skip tickers it cannot download — those
    stocks simply won't appear in the panel for their respective windows.
  - CAIRN: Cairn India merged into Vedanta (VEDL) in 2017; yfinance has no
    historical data for CAIRN.NS.
  - BHARTIINFRA became INDUSTOWER.NS but yfinance doesn't map old name.
  - HPCL.NS: no 2015-era data on yfinance (try HINDPETRO.NS as alternate).
  - IBULHSGFIN.NS: no yfinance data.
  - Source snapshot for 2021+ changes is dated 8 Dec 2025 — there may be one
    more rejig since (~late March 2026) not reflected here.
  - HDFC, TATAMOTORS, and ZOMATO.NS/ETERNAL.NS have corporate-action wrinkles
    (merger, demerger, rename) worth double-checking in yfinance.
"""

import pandas as pd

# ─── 2015-01-01 base ─────────────────────────────────────────────────────────
# Reconstructed by tracing backward through all events from 2015-2020.
# Verified: exactly 50 stocks, no gaps.
base_2015_01_01 = [
    "ACC", "AMBUJACEM", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO",
    "BANKBARODA", "BHARTIARTL", "BHEL", "BPCL", "CAIRN",
    "CIPLA", "COALINDIA", "DLF", "DRREDDY", "GAIL",
    "GRASIM", "HCLTECH", "HDFC", "HDFCBANK", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "IDFC", "INDUSINDBK",
    "INFY", "ITC", "JSPL", "KOTAKBANK", "LT",
    "LUPIN", "MARUTI", "MM", "NMDC", "NTPC",
    "ONGC", "PNB", "POWERGRID", "RELIANCE", "SBIN",
    "SUNPHARMA", "TATAMOTORS", "TATAPOWER", "TATASTEEL", "TCS",
    "TECHM", "ULTRACEMCO", "VEDL", "WIPRO", "ZEEL",
]
assert len(base_2015_01_01) == 50, f"Expected 50, got {len(base_2015_01_01)}"

# ─── All events 2015-2025 ─────────────────────────────────────────────────────
# Format: (effective_date, [out_tickers], [in_tickers])
# Sources: NSE/niftyindices.com announcements, Wikipedia replacement history.
events = [
    # 2015
    ("2015-03-27", ["DLF", "JSPL"],            ["IDEA", "YESBANK"]),
    ("2015-05-29", ["IDFC"],                   ["BOSCHLTD"]),
    ("2015-09-28", ["NMDC"],                   ["ADANIPORTS"]),
    # 2016
    ("2016-04-01", ["CAIRN", "PNB", "VEDL"],   ["AUROPHARMA", "BHARTIINFRA", "EICHERMOT"]),
    # 2017
    ("2017-03-31", ["BHEL", "IDEA"],           ["IOC", "IBULHSGFIN"]),
    ("2017-05-26", ["GRASIM"],                 ["VEDL"]),   # Aditya Birla scheme of arrangement
    ("2017-09-29", ["ACC"],                    ["BAJFINANCE"]),
    # 2018
    ("2018-04-02", ["BANKBARODA", "TATAPOWER", "AMBUJACEM"], ["HPCL", "UPL", "BAJAJFINSV"]),
    ("2018-09-28", ["AUROPHARMA", "BOSCHLTD", "LUPIN"],       ["TITAN", "GRASIM", "JSWSTEEL"]),
    # 2019
    ("2019-03-29", ["HPCL"],                   ["BRITANNIA"]),
    ("2019-09-27", ["IBULHSGFIN"],             ["NESTLEIND"]),
    # 2020
    ("2020-03-27", ["YESBANK"],                ["SHREECEM"]),
    ("2020-07-31", ["VEDL"],                   ["HDFCLIFE"]),
    ("2020-09-25", ["BHARTIINFRA", "ZEEL"],    ["SBILIFE", "DIVISLAB"]),
    # 2021
    ("2021-03-31", ["GAIL"],                   ["TATACONSUM"]),
    # 2022
    ("2022-03-31", ["IOC"],                    ["APOLLOHOSP"]),
    ("2022-09-30", ["SHREECEM"],               ["ADANIENT"]),
    # 2023
    ("2023-07-13", ["HDFC"],                   ["LTIM"]),       # HDFC merged into HDFC Bank
    # 2024
    ("2024-03-28", ["UPL"],                    ["SHRIRAMFIN"]),
    ("2024-09-30", ["DIVISLAB"],               ["BEL"]),
    ("2024-09-30", ["LTIM"],                   ["TRENT"]),
    # 2025
    ("2025-03-28", ["BPCL"],                   ["JIOFIN"]),
    ("2025-03-28", ["BRITANNIA"],              ["ETERNAL"]),   # Zomato renamed to Eternal
    ("2025-09-30", ["HEROMOTOCO"],             ["INDIGO"]),
    ("2025-09-30", ["INDUSINDBK"],             ["MAXHEALTH"]),
]

# ─── Generate CSV ─────────────────────────────────────────────────────────────
rows = []
current = set(base_2015_01_01)


def emit(date, members):
    for t in sorted(members):
        rows.append({"date": date, "ticker": f"{t}.NS"})


# Emit the opening snapshot
emit("2015-01-01", current)

# Walk through each event chronologically
for date, outs, ins in events:
    for out_ticker in outs:
        assert out_ticker in current, (
            f"Event error at {date}: {out_ticker} not in current set. "
            f"Current: {sorted(current)}"
        )
        current.remove(out_ticker)
    for in_ticker in ins:
        current.add(in_ticker)
    assert len(current) == 50, f"At {date}: set size = {len(current)}, expected 50"
    emit(date, current)

df = pd.DataFrame(rows)
df.to_csv("constituents_history.csv", index=False)

print(f"Wrote {len(df)} rows across {df['date'].nunique()} snapshots to constituents_history.csv")
print(f"Date range: {df['date'].min()} → {df['date'].max()}")
last_date = events[-1][0]
print(f"Final snapshot ({last_date}) has {len(current)} members — should be 50: {len(current) == 50}")
print("\nFinal 50 (2025-09-30):", sorted(current))
print("\nAll snapshot dates:", sorted(df['date'].unique()))

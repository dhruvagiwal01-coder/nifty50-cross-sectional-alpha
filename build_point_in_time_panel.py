"""
Phase 1: Build a survivorship-bias-free, point-in-time panel dataset for
cross-sectional ranking, covering Nifty 50 (or any universe you feed it).

INPUT you need to provide: a "constituents history" file listing, for each
snapshot date, which tickers were in the index at that time — long-format
CSV with exactly two columns:
    date,ticker
    2021-01-01,RELIANCE.NS
    2021-01-01,TCS.NS
    2021-01-01,HDFCBANK.NS
    2021-03-31,TATACONSUM.NS
    ...
One row per (snapshot_date, member_ticker); a new snapshot date only needs
to appear when membership actually changed. Generate this with
generate_constituents_history.py (reconstructed by hand from Wikipedia's
NIFTY 50 dated replacement history back to 2021 — see that script's
docstring for caveats) and save the output as constituents_history.csv
next to this script.

WHY THIS MATTERS: downloading 5 years of price history for today's Nifty 50
and training on all of it is survivorship-biased — it silently excludes every
stock that got removed from the index along the way (frequently the weaker
performers), which flatters the backtest. This script only keeps a stock's
rows for the actual dates it was really in the index.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path

# ==============================================================
# CONFIG
# ==============================================================
CONSTITUENTS_FILE = "constituents_history.csv"   # date,ticker long-format file — see docstring
BENCHMARK_TICKER = "^NSEI"                        # Nifty 50 index, for excess-return labels
FORWARD_RETURN_DAYS = 20                          # label horizon; try 60 as a second variant later
OUTPUT_FILE = "panel_dataset.parquet"

# ==============================================================
# 1. Load point-in-time membership snapshots and turn them into
#    explicit (ticker, valid_from, valid_to) intervals — each snapshot's
#    membership set holds until the next snapshot. Deliberately avoids
#    pivot_table/reindex/fillna with boolean fill values: that path is
#    fragile across pandas versions (dtype upcasting on ffill/fillna
#    can silently turn True/False into an object dtype and break
#    downstream boolean indexing).
# ==============================================================
def load_membership_intervals(path, panel_end_date):
    snap = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    all_tickers = sorted(snap["ticker"].unique())
    snapshot_dates = sorted(snap["date"].unique())

    intervals = []
    for i, sdate in enumerate(snapshot_dates):
        members = snap.loc[snap["date"] == sdate, "ticker"].tolist()
        valid_from = sdate
        valid_to = snapshot_dates[i + 1] - pd.Timedelta(days=1) if i + 1 < len(snapshot_dates) else panel_end_date
        for t in members:
            intervals.append({"ticker": t, "valid_from": valid_from, "valid_to": valid_to})

    return pd.DataFrame(intervals), all_tickers, snapshot_dates


# panel_end_date is a rough upper bound; refined once we know the panel's actual date range.
_snap_preview = pd.read_csv(CONSTITUENTS_FILE, parse_dates=["date"])
universe = sorted(_snap_preview["ticker"].unique())
print(f"Universe: {len(universe)} distinct tickers ever seen across all snapshots")
print(f"Snapshot dates: {_snap_preview['date'].min().date()} to {_snap_preview['date'].max().date()}")

# ==============================================================
# 2. Download price history for every ticker that was EVER a member,
#    plus the benchmark. A stock still trades on NSE after being
#    dropped from the index (removal != delisting in most cases),
#    so yfinance should still have its full history.
# ==============================================================
print(f"\nDownloading price history for {len(universe)} stocks + benchmark...")
price_data = {}
failed = []
for ticker in universe:
    h = None
    # Try the NSE symbol, then retry once (transient API hiccups happen),
    # then fall back to the BSE listing before giving up.
    for attempt_ticker in (ticker, ticker, ticker.replace(".NS", ".BO")):
        try:
            h = yf.download(attempt_ticker, period="max", progress=False, threads=False)
            if isinstance(h.columns, pd.MultiIndex):
                h.columns = h.columns.droplevel(1)
            if len(h) > 0:
                break
            h = None
        except Exception:
            h = None
    if h is not None:
        price_data[ticker] = h[["Close", "Volume"]]
    else:
        failed.append(ticker)

if failed:
    print(f"⚠️ Could not fetch data for {len(failed)} ticker(s): {failed}")
    print("   Tried the NSE symbol (twice, in case of a transient error) and the BSE symbol.")
    print("   Remaining failures are usually a genuinely delisted/merged instrument with no")
    print("   surviving Yahoo history (e.g. an acquirer absorbed the company entirely) — these")
    print("   tickers are simply dropped from the panel; everything else proceeds normally.")

benchmark = yf.download(BENCHMARK_TICKER, period="max", progress=False)
if isinstance(benchmark.columns, pd.MultiIndex):
    benchmark.columns = benchmark.columns.droplevel(1)
benchmark = benchmark[["Close"]].rename(columns={"Close": "Benchmark_Close"})

# ==============================================================
# 3. Per-stock feature engineering (same building blocks as before)
#    plus the forward excess-return label and liquidity/vol proxies.
# ==============================================================
def engineer_features(df):
    df = df.copy()
    df['roc_5'] = df['Close'].pct_change(periods=5) * 100
    df['roc_21'] = df['Close'].pct_change(periods=21) * 100
    df['sma_20'] = df['Close'].rolling(window=20).mean()
    df['sma_20_ratio'] = df['Close'] / df['sma_20']

    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi_14'] = 100 - (100 / (1 + rs))

    df['volume_ratio'] = df['Volume'] / df['Volume'].rolling(window=20).mean()

    df['std_20'] = df['Close'].rolling(window=20).std()
    df['upper_band'] = df['sma_20'] + (df['std_20'] * 2)
    df['lower_band'] = df['sma_20'] - (df['std_20'] * 2)
    df['dist_from_upper'] = (df['Close'] - df['upper_band']) / df['Close']
    df['dist_from_lower'] = (df['Close'] - df['lower_band']) / df['Close']
    df['band_width'] = (df['upper_band'] - df['lower_band']) / df['sma_20']

    # Liquidity proxy (stand-in for market cap / tradability, since free
    # historical shares-outstanding data isn't reliably available)
    df['avg_traded_value_20'] = (df['Close'] * df['Volume']).rolling(window=20).mean()

    # Realized volatility proxy, for the volatility filter
    df['realized_vol_20'] = df['Close'].pct_change().rolling(window=20).std() * np.sqrt(252) * 100

    # Forward N-day return (the raw ingredient for the label — NOT yet excess return)
    df['fwd_return'] = (df['Close'].shift(-FORWARD_RETURN_DAYS) / df['Close'] - 1) * 100
    return df


benchmark['fwd_benchmark_return'] = (
    benchmark['Benchmark_Close'].shift(-FORWARD_RETURN_DAYS) / benchmark['Benchmark_Close'] - 1
) * 100

panel_rows = []
for ticker, raw in price_data.items():
    feat = engineer_features(raw)
    feat = feat.join(benchmark['fwd_benchmark_return'], how='left')
    feat['fwd_excess_return'] = feat['fwd_return'] - feat['fwd_benchmark_return']
    feat['ticker'] = ticker
    feat = feat.reset_index().rename(columns={feat.reset_index().columns[0]: 'date'})
    panel_rows.append(feat)

panel = pd.concat(panel_rows, ignore_index=True)

# ==============================================================
# 4. THE SURVIVORSHIP-BIAS FIX: keep only (date, ticker) rows that fall
#    inside a real membership interval for that ticker — no pivoting,
#    no boolean-fill dtype issues, just a merge + date-range filter.
# ==============================================================
panel_end_date = panel['date'].max()
membership_intervals, _, _ = load_membership_intervals(CONSTITUENTS_FILE, panel_end_date)

panel = panel.merge(membership_intervals, on='ticker', how='inner')
panel = panel[(panel['date'] >= panel['valid_from']) & (panel['date'] <= panel['valid_to'])]
panel = panel.drop(columns=['valid_from', 'valid_to']).drop_duplicates(subset=['date', 'ticker'])

# ==============================================================
# 5. Clean up and save
# ==============================================================
feature_cols = [
    'roc_5', 'roc_21', 'sma_20_ratio', 'rsi_14', 'volume_ratio',
    'dist_from_upper', 'dist_from_lower', 'band_width',
    'avg_traded_value_20', 'realized_vol_20'
]
keep_cols = ['date', 'ticker'] + feature_cols + ['fwd_excess_return']
panel = panel[keep_cols].dropna(subset=feature_cols)

# Rows with no fwd_excess_return are the most recent FORWARD_RETURN_DAYS —
# keep them (they're your live/inference rows) but they can't be used for training.
panel = panel.sort_values(['date', 'ticker']).reset_index(drop=True)

print(f"\nFinal panel: {len(panel)} (date, ticker) rows across {panel['ticker'].nunique()} tickers")
print(f"Trainable rows (label known): {panel['fwd_excess_return'].notna().sum()}")
print(f"Live/inference rows (label not yet known): {panel['fwd_excess_return'].isna().sum()}")

panel.to_parquet(OUTPUT_FILE, index=False)
print(f"\n✅ Saved to {OUTPUT_FILE}")
print(panel.head(10).to_string(index=False))
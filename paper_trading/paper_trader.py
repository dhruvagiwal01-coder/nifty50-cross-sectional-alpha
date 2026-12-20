"""
Live Automated Paper Trading Engine — Cross-Sectional Nifty 50 ML Alpha
========================================================================
Tracks real-time out-of-sample forward performance starting from 2026-10-22.
No real broker connection or live capital is ever committed — purely simulated
holdings marked to live market prices via yfinance.

Key Capabilities:
  1. Live Dynamic Feature Engineering: On each 20-day rebalance date, downloads
     recent OHLCV data for all current Nifty 50 constituents to compute fresh
     cross-sectional technical signals (ROC, RSI, SMA ratio, Bollinger bands,
     liquidity proxy, realized volatility).
  2. Model Scoring & Filtering: Trains LightGBM on historical rolling window,
     filters out the bottom 10% illiquid and top 10% excessively volatile names,
     and selects the highest-scoring top 10 stocks.
  3. Proper Cash & NAV Accounting: Tracks exact cash balances across rebalancing
     cycles (NAV = Cash + Position Value) with full audit trails.
  4. Daily Mark-to-Market: Daily post-market close updates of live prices,
     unrealized P&L, benchmark return, and excess alpha.
"""

import os
import sys
import json
import time

# Auto-inject virtualenv site-packages if running with system python
_CURRENT_DIR = os.path.dirname(os.path.realpath(__file__))
_REPO_DIR = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
_PROJECTS_DIR = os.path.abspath(os.path.join(_CURRENT_DIR, "../.."))
_py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
_CANDIDATE_PATHS = [
    os.path.join(_REPO_DIR, f".venv/lib/{_py_ver}/site-packages"),
    os.path.join(_PROJECTS_DIR, f".venv/lib/{_py_ver}/site-packages"),
]
for _p in _CANDIDATE_PATHS:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd
import numpy as np
import lightgbm as lgb
import yfinance as yf
from datetime import datetime

# ==============================================================
# CONFIG & PATHS
# ==============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
PANEL_FILE = os.path.join(PROJECT_DIR, "panel_dataset.parquet")
CONSTITUENTS_FILE = os.path.join(PROJECT_DIR, "constituents_history.csv")

LEDGER_DIR = os.path.join(BASE_DIR, "ledger")
os.makedirs(LEDGER_DIR, exist_ok=True)

HOLDINGS_FILE = os.path.join(LEDGER_DIR, "holdings.csv")
TRADE_LOG_FILE = os.path.join(LEDGER_DIR, "trade_log.csv")
NAV_HISTORY_FILE = os.path.join(LEDGER_DIR, "daily_nav_history.csv")
CASH_FILE = os.path.join(LEDGER_DIR, "cash.json")

BENCHMARK_TICKER = "^NSEI"
STARTING_CAPITAL = 1_000_000.0  # ₹10 Lakhs initial paper capital
PORTFOLIO_SIZE = 10
REBALANCE_DAYS = 20
TRAIN_WINDOW_MONTHS = 18

TOP_DECILE_PCT = 0.90
LIQUIDITY_PCT_FLOOR = 0.10
MAX_VOL_PCT = 0.90

FEATURE_COLS = [
    'roc_5', 'roc_21', 'sma_20_ratio', 'rsi_14', 'volume_ratio',
    'dist_from_upper', 'dist_from_lower', 'band_width',
    'avg_traded_value_20', 'realized_vol_20'
]

HOLDINGS_COLS = [
    "ticker", "entry_date", "entry_price", "qty", "allocated_capital",
    "entry_nifty_level", "pred_prob"
]


# ==============================================================
# CASH MANAGEMENT
# ==============================================================
def load_cash(default=0.0):
    if os.path.exists(CASH_FILE):
        try:
            with open(CASH_FILE, "r") as f:
                data = json.load(f)
                return float(data.get("cash", default))
        except Exception:
            pass
    return float(default)


def save_cash(amount):
    with open(CASH_FILE, "w") as f:
        json.dump({"cash": round(float(amount), 2)}, f, indent=2)


# ==============================================================
# DATA & PRICE FETCHING
# ==============================================================
def fetch_single_price(ticker, retries=2):
    for attempt in range(retries):
        try:
            h = yf.download(ticker, period="5d", progress=False)
            if isinstance(h.columns, pd.MultiIndex):
                h.columns = h.columns.droplevel(1)
            if not h.empty:
                return float(h["Close"].iloc[-1])
        except Exception:
            time.sleep(1)
    return None


def fetch_live_prices(tickers):
    prices = {}
    failed = []
    for t in tickers:
        p = fetch_single_price(t)
        if p is not None and p > 0:
            prices[t] = p
        else:
            failed.append(t)
    return prices, failed


def fetch_index_level():
    return fetch_single_price(BENCHMARK_TICKER)


# ==============================================================
# DYNAMIC LIVE FEATURE ENGINEERING
# ==============================================================
def compute_live_features():
    """
    Pulls recent 3-month OHLCV data for all current Nifty 50 constituents,
    calculates today's 10 technical, momentum, liquidity, and volatility features.
    """
    if not os.path.exists(CONSTITUENTS_FILE):
        return pd.DataFrame()

    snap = pd.read_csv(CONSTITUENTS_FILE)
    latest_snap_date = snap['date'].max()
    tickers = sorted(snap[snap['date'] == latest_snap_date]['ticker'].unique())

    # Map tickers if necessary
    ticker_map = {'TATAMOTORS.NS': 'TMPV.NS', 'MM.NS': 'M&M.NS'}
    download_tickers = [ticker_map.get(t, t) for t in tickers]

    print(f"📡 Fetching latest market history for {len(download_tickers)} constituents...")
    raw = yf.download(download_tickers, period="3mo", progress=False)
    if raw.empty or not isinstance(raw.columns, pd.MultiIndex):
        return pd.DataFrame()

    rows = []
    for t in download_tickers:
        try:
            sub = pd.DataFrame({
                'Close': raw['Close'][t].dropna(),
                'Volume': raw['Volume'][t].dropna()
            })
            if len(sub) < 25:
                continue

            df = sub.copy()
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

            df['avg_traded_value_20'] = (df['Close'] * df['Volume']).rolling(window=20).mean()
            df['realized_vol_20'] = df['Close'].pct_change().rolling(window=20).std() * np.sqrt(252) * 100

            last_row = df.iloc[-1].to_dict()
            last_row['ticker'] = t
            last_row['date'] = df.index[-1]
            rows.append(last_row)
        except Exception:
            pass

    return pd.DataFrame(rows)


# ==============================================================
# MODEL TRAINING & RANKING
# ==============================================================
def train_model(panel, asof_date):
    labeled = panel.dropna(subset=['fwd_excess_return']).copy()
    labeled['rank_pct'] = labeled.groupby('date')['fwd_excess_return'].rank(pct=True)
    labeled['is_top_decile'] = (labeled['rank_pct'] >= TOP_DECILE_PCT).astype(int)

    window_start = asof_date - pd.DateOffset(months=TRAIN_WINDOW_MONTHS)
    train_df = labeled[(labeled['date'] >= window_start) & (labeled['date'] < asof_date)]

    if train_df.empty:
        raise RuntimeError(f"No labeled training data between {window_start.date()} and {asof_date.date()}")

    model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        is_unbalance=True, random_state=42, verbosity=-1
    )
    model.fit(train_df[FEATURE_COLS], train_df['is_top_decile'])
    return model, len(train_df)


def select_top_basket(panel, asof_date, model):
    """
    Selects top 10 stocks by computing fresh technical features.
    Falls back to latest panel slice only if online data is unavailable.
    """
    print("\n🔍 Computing fresh cross-sectional features for universe...")
    day_df = compute_live_features()

    if day_df.empty:
        print("⚠️ Warning: Live feature computation unavailable. Falling back to panel dataset.")
        day_df = panel[panel['date'] == asof_date].copy()
        if day_df.empty:
            day_df = panel[panel['date'] == panel['date'].max()].copy()
    else:
        print(f"✅ Successfully computed live indicators for {len(day_df)} stocks as of {day_df['date'].iloc[0].date()}.")

    liq_floor = day_df['avg_traded_value_20'].quantile(LIQUIDITY_PCT_FLOOR)
    vol_cap = day_df['realized_vol_20'].quantile(MAX_VOL_PCT)

    eligible = day_df[(day_df['avg_traded_value_20'] >= liq_floor) &
                       (day_df['realized_vol_20'] <= vol_cap)].copy()

    if len(eligible) < PORTFOLIO_SIZE:
        eligible = day_df.copy()

    eligible['pred_prob'] = model.predict_proba(eligible[FEATURE_COLS])[:, 1]
    top_picks = eligible.sort_values('pred_prob', ascending=False).head(PORTFOLIO_SIZE)
    return top_picks


# ==============================================================
# LEDGER OPERATIONS
# ==============================================================
def load_holdings():
    if not os.path.exists(HOLDINGS_FILE):
        return pd.DataFrame(columns=HOLDINGS_COLS)
    return pd.read_csv(HOLDINGS_FILE)


def save_holdings(df):
    df.to_csv(HOLDINGS_FILE, index=False)


def log_trades(trades):
    if not trades:
        return
    df = pd.DataFrame(trades)
    df.to_csv(TRADE_LOG_FILE, mode='a', header=not os.path.exists(TRADE_LOG_FILE), index=False)


def record_nav_entry(row):
    df_new = pd.DataFrame([row])
    if os.path.exists(NAV_HISTORY_FILE):
        hist = pd.read_csv(NAV_HISTORY_FILE)
        # Avoid duplicate row for the exact same date
        if hist['date'].iloc[-1] == row['date']:
            hist.iloc[-1] = row
            hist.to_csv(NAV_HISTORY_FILE, index=False)
            return
    df_new.to_csv(NAV_HISTORY_FILE, mode='a', header=not os.path.exists(NAV_HISTORY_FILE), index=False)


# ==============================================================
# CORE EXECUTION LOOP
# ==============================================================
def run_paper_trader():
    print("=" * 80)
    print("LIVE PAPER TRADING ENGINE — CROSS-SECTIONAL NIFTY 50 LIGHTGBM STRATEGY")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}")
    print("=" * 80)

    if not os.path.exists(PANEL_FILE):
        print(f"❌ Error: {PANEL_FILE} not found.")
        sys.exit(1)

    panel = pd.read_parquet(PANEL_FILE)
    panel['date'] = pd.to_datetime(panel['date'])
    today_dt = pd.Timestamp.now().normalize()
    asof_date = panel['date'].max()

    holdings = load_holdings()
    current_nifty = fetch_index_level()
    if current_nifty is None:
        print("⚠️ Warning: Could not fetch live Nifty 50 level. Proceeding with last available.")

    # ----------------------------------------------------------
    # Case 1: Initial Launch (Book is Empty)
    # ----------------------------------------------------------
    if holdings.empty:
        print("\n🚀 INITIALIZING FRESH PAPER BOOK")
        print(f"Starting Capital: ₹{STARTING_CAPITAL:,.2f}")
        print(f"Benchmark (^NSEI) Baseline: {current_nifty:,.2f}" if current_nifty else "Benchmark: N/A")

        print("\nTraining LightGBM model on historical 18-month rolling window...")
        model, n_samples = train_model(panel, asof_date)
        print(f"Model trained on {n_samples:,} observations across {panel['ticker'].nunique()} stocks.")

        top_picks = select_top_basket(panel, asof_date, model)
        tickers = top_picks['ticker'].tolist()
        print(f"\nModel selected top {len(tickers)} cross-sectional candidates.")

        print("Fetching live market entry prices...")
        live_prices, failed = fetch_live_prices(tickers)
        if failed:
            print(f"⚠️ Warning: Missing live price for {failed}. Adjusting allocation.")
            top_picks = top_picks[~top_picks['ticker'].isin(failed)]

        allocated_capital_per_stock = STARTING_CAPITAL / len(top_picks)
        new_holdings = []
        trade_logs = []

        total_invested = 0.0
        for _, r in top_picks.iterrows():
            t = r['ticker']
            price = live_prices[t]
            qty = int(allocated_capital_per_stock // price)
            position_cost = qty * price
            total_invested += position_cost

            new_holdings.append({
                "ticker": t,
                "entry_date": today_dt.strftime("%Y-%m-%d"),
                "entry_price": round(price, 2),
                "qty": qty,
                "allocated_capital": round(position_cost, 2),
                "entry_nifty_level": round(current_nifty, 2) if current_nifty else 0.0,
                "pred_prob": round(float(r['pred_prob']), 4)
            })

            trade_logs.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "date": today_dt.strftime("%Y-%m-%d"),
                "action": "BUY",
                "ticker": t,
                "qty": qty,
                "price": round(price, 2),
                "cash_flow": round(-position_cost, 2),
                "nifty_level": round(current_nifty, 2) if current_nifty else 0.0,
                "note": "Initial Portfolio Construction"
            })

        cash_balance = STARTING_CAPITAL - total_invested
        save_cash(cash_balance)
        holdings_df = pd.DataFrame(new_holdings)
        save_holdings(holdings_df)
        log_trades(trade_logs)

        record_nav_entry({
            "date": today_dt.strftime("%Y-%m-%d"),
            "portfolio_value": round(total_invested, 2),
            "cash": round(cash_balance, 2),
            "total_nav": round(STARTING_CAPITAL, 2),
            "unrealized_pnl": 0.0,
            "total_return_pct": 0.0,
            "nifty_level": round(current_nifty, 2) if current_nifty else 0.0,
            "nifty_return_pct": 0.0,
            "excess_alpha_pct": 0.0,
            "rebalance_cycle_day": 1
        })

        print("\n✅ New Positions Opened Successfully:")
        print(holdings_df[["ticker", "qty", "entry_price", "allocated_capital", "pred_prob"]].to_string(index=False))
        print(f"\nTotal Invested: ₹{total_invested:,.2f} | Cash Reserve: ₹{cash_balance:,.2f} | NAV: ₹{STARTING_CAPITAL:,.2f}")
        return

    # ----------------------------------------------------------
    # Case 2: Existing Book (Mark to Market & Check Rebalance)
    # ----------------------------------------------------------
    entry_date = pd.to_datetime(holdings['entry_date'].iloc[0])
    calendar_days = (today_dt - entry_date).days
    trading_days_elapsed = int(np.busday_count(entry_date.strftime('%Y-%m-%d'), today_dt.strftime('%Y-%m-%d'))) + 1

    print(f"\nActive Portfolio: {len(holdings)} holdings (Entry: {entry_date.date()}, Cycle Day {trading_days_elapsed}/{REBALANCE_DAYS})")

    tickers = holdings['ticker'].tolist()
    live_prices, failed = fetch_live_prices(tickers)

    holdings['live_price'] = holdings.apply(lambda r: live_prices.get(r['ticker'], r['entry_price']), axis=1)
    holdings['current_value'] = holdings['live_price'] * holdings['qty']
    holdings['unrealized_pnl'] = holdings['current_value'] - holdings['allocated_capital']
    holdings['pnl_pct'] = (holdings['unrealized_pnl'] / holdings['allocated_capital']) * 100

    total_position_value = holdings['current_value'].sum()
    cash_balance = load_cash(default=22279.85)

    total_nav = total_position_value + cash_balance
    total_return_pct = ((total_nav - STARTING_CAPITAL) / STARTING_CAPITAL) * 100

    # Initial Nifty baseline from inception
    initial_nifty = 22687.65
    nifty_return_pct = ((current_nifty - initial_nifty) / initial_nifty * 100) if (initial_nifty and current_nifty) else 0.0
    alpha_pct = total_return_pct - nifty_return_pct

    # Print live report
    print("\n" + "-" * 80)
    print("CURRENT LIVE HOLDINGS & REAL-TIME PERFORMANCE")
    print("-" * 80)
    display_df = holdings[['ticker', 'qty', 'entry_price', 'live_price', 'current_value', 'unrealized_pnl', 'pnl_pct']].copy()
    display_df.columns = ['Ticker', 'Qty', 'Entry Price', 'Live Price', 'Value (₹)', 'P&L (₹)', 'P&L (%)']
    print(display_df.to_string(index=False))
    print("-" * 80)
    print(f"Total Portfolio Value:   ₹{total_position_value:,.2f}")
    print(f"Cash Reserve:            ₹{cash_balance:,.2f}")
    print(f"Current Total NAV:       ₹{total_nav:,.2f}  ({total_return_pct:+.2f}%)")
    nifty_str = f"{current_nifty:,.2f}" if current_nifty is not None else "N/A"
    print(f"Nifty 50 Benchmark:      {nifty_str}  ({nifty_return_pct:+.2f}%)")
    print(f"Net Alpha Generated:     {alpha_pct:+.2f}%")
    print("-" * 80)

    # Log daily snapshot
    record_nav_entry({
        "date": today_dt.strftime("%Y-%m-%d"),
        "portfolio_value": round(total_position_value, 2),
        "cash": round(cash_balance, 2),
        "total_nav": round(total_nav, 2),
        "unrealized_pnl": round(holdings['unrealized_pnl'].sum(), 2),
        "total_return_pct": round(total_return_pct, 2),
        "nifty_level": round(current_nifty, 2) if current_nifty else 0.0,
        "nifty_return_pct": round(nifty_return_pct, 2),
        "excess_alpha_pct": round(alpha_pct, 2),
        "rebalance_cycle_day": trading_days_elapsed
    })

    # ----------------------------------------------------------
    # Rebalance Condition (20 trading days elapsed)
    # ----------------------------------------------------------
    if trading_days_elapsed >= REBALANCE_DAYS:
        print(f"\n🔄 REBALANCE TRIGGERED: Cycle completed ({trading_days_elapsed} days >= {REBALANCE_DAYS})")
        print("Closing current positions to realize P&L and rotating book...")

        sell_trades = []
        sale_proceeds = 0.0
        for _, r in holdings.iterrows():
            pos_val = r['current_value']
            sale_proceeds += pos_val
            sell_trades.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "date": today_dt.strftime("%Y-%m-%d"),
                "action": "SELL",
                "ticker": r['ticker'],
                "qty": r['qty'],
                "price": round(r['live_price'], 2),
                "cash_flow": round(pos_val, 2),
                "nifty_level": round(current_nifty, 2) if current_nifty else 0.0,
                "realized_pnl": round(r['unrealized_pnl'], 2),
                "note": "20-Day Cycle Rebalance"
            })
        log_trades(sell_trades)

        # Total capital available for redeployment = position sale proceeds + existing cash buffer
        total_available_capital = sale_proceeds + cash_balance
        print(f"Realized Sale Proceeds:  ₹{sale_proceeds:,.2f}")
        print(f"Prior Cash Reserve:      ₹{cash_balance:,.2f}")
        print(f"Total Capital for Cycle: ₹{total_available_capital:,.2f}")

        # Retrain model and compute fresh live features to select brand new basket
        model, _ = train_model(panel, asof_date)
        top_picks = select_top_basket(panel, asof_date, model)
        live_prices_new, _ = fetch_live_prices(top_picks['ticker'].tolist())

        alloc_per_stock = total_available_capital / len(top_picks)
        new_holdings_rows = []
        buy_trades = []
        new_invested = 0.0

        for _, r in top_picks.iterrows():
            t = r['ticker']
            price = live_prices_new.get(t, fetch_single_price(t))
            qty = int(alloc_per_stock // price)
            cost = qty * price
            new_invested += cost

            new_holdings_rows.append({
                "ticker": t,
                "entry_date": today_dt.strftime("%Y-%m-%d"),
                "entry_price": round(price, 2),
                "qty": qty,
                "allocated_capital": round(cost, 2),
                "entry_nifty_level": round(current_nifty, 2) if current_nifty else 0.0,
                "pred_prob": round(float(r['pred_prob']), 4)
            })

            buy_trades.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "date": today_dt.strftime("%Y-%m-%d"),
                "action": "BUY",
                "ticker": t,
                "qty": qty,
                "price": round(price, 2),
                "cash_flow": round(-cost, 2),
                "nifty_level": round(current_nifty, 2) if current_nifty else 0.0,
                "note": "New 20-Day Cycle Rebalance"
            })

        new_cash_balance = total_available_capital - new_invested
        save_cash(new_cash_balance)
        new_holdings_df = pd.DataFrame(new_holdings_rows)
        save_holdings(new_holdings_df)
        log_trades(buy_trades)

        record_nav_entry({
            "date": today_dt.strftime("%Y-%m-%d"),
            "portfolio_value": round(new_invested, 2),
            "cash": round(new_cash_balance, 2),
            "total_nav": round(total_available_capital, 2),
            "unrealized_pnl": 0.0,
            "total_return_pct": round(((total_available_capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100, 2),
            "nifty_level": round(current_nifty, 2) if current_nifty else 0.0,
            "nifty_return_pct": round(nifty_return_pct, 2),
            "excess_alpha_pct": round(alpha_pct, 2),
            "rebalance_cycle_day": 1
        })

        print("\n✅ Rebalance Complete! Fresh Top 10 Basket Deployed:")
        print(new_holdings_df[["ticker", "qty", "entry_price", "allocated_capital", "pred_prob"]].to_string(index=False))
        print(f"\nNew Invested Capital: ₹{new_invested:,.2f} | Remaining Cash Buffer: ₹{new_cash_balance:,.2f}")
    else:
        days_left = REBALANCE_DAYS - trading_days_elapsed
        print(f"\nNext rebalance in approximately {days_left} trading days.")


if __name__ == "__main__":
    run_paper_trader()

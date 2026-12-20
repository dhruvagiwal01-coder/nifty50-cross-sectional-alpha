"""
Paper Trading Live Performance Dashboard
========================================
Run this anytime (`./view_dashboard.sh` or `python dashboard.py`) to inspect:
- Portfolio NAV, Total Return, and Cash
- Holdings marked to market with real-time P&L
- Comparison against Nifty 50 (^NSEI)
- Rebalance cycle status (Day X of 20)
- Recent trade log

Auto Catch-Up: If the Mac was asleep at 4:30 PM, this dashboard automatically
catches up and marks the portfolio to market on the spot when opened.
Pass `--live` or `-l` to force fresh real-time quotes during trading hours.
"""

import os
import sys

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
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LEDGER_DIR = os.path.join(BASE_DIR, "ledger")
HOLDINGS_FILE = os.path.join(LEDGER_DIR, "holdings.csv")
NAV_FILE = os.path.join(LEDGER_DIR, "daily_nav_history.csv")
TRADE_LOG_FILE = os.path.join(LEDGER_DIR, "trade_log.csv")
STARTING_CAPITAL = 1_000_000.0


def display_dashboard(live_refresh=False):
    print("\n" + "=" * 80)
    print("📈 NIFTY 50 CROSS-SECTIONAL ML ALPHA — PAPER TRADING DASHBOARD")
    print(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}")
    print("=" * 80)

    if not os.path.exists(HOLDINGS_FILE) or not os.path.exists(NAV_FILE):
        print("\n⚠️ No paper trading history found yet.")
        print("Run `python paper_trader.py` to initialize today's portfolio basket.\n")
        return

    holdings_df = pd.read_csv(HOLDINGS_FILE)
    nav_df = pd.read_csv(NAV_FILE)

    if holdings_df.empty or nav_df.empty:
        print("\n⚠️ Ledger is empty. Run `python paper_trader.py` first.\n")
        return

    # Auto catch-up: if today is a weekday after 15:30 IST and today's mark is missing, update automatically
    today_str = datetime.now().strftime("%Y-%m-%d")
    is_weekday = datetime.now().weekday() < 5
    is_post_market = datetime.now().hour > 15 or (datetime.now().hour == 15 and datetime.now().minute >= 30)

    if (nav_df['date'].max() < today_str and is_weekday and is_post_market) or live_refresh:
        try:
            from paper_trader import run_paper_trader
            print("⚡ Syncing latest market prices and updating ledger...")
            run_paper_trader()
            holdings_df = pd.read_csv(HOLDINGS_FILE)
            nav_df = pd.read_csv(NAV_FILE)
        except Exception as e:
            print(f"⚠️ Could not sync live prices ({e}). Showing last recorded ledger state.")

    latest_nav = nav_df.iloc[-1]
    cycle_day = int(latest_nav.get("rebalance_cycle_day", 1))

    current_nav = latest_nav["total_nav"]
    portfolio_val = latest_nav["portfolio_value"]
    cash = latest_nav["cash"]
    total_ret_pct = latest_nav["total_return_pct"]
    nifty_ret_pct = latest_nav["nifty_return_pct"]
    alpha_pct = latest_nav["excess_alpha_pct"]
    nifty_level = latest_nav["nifty_level"]

    ret_sign = "🟢" if total_ret_pct >= 0 else "🔴"
    alpha_sign = "🟢" if alpha_pct >= 0 else "🔴"

    print("\n💼 PORTFOLIO PERFORMANCE SUMMARY")
    print("-" * 80)
    print(f"  Starting Capital:      ₹{STARTING_CAPITAL:,.2f}")
    print(f"  Current Total NAV:     ₹{current_nav:,.2f}  {ret_sign} ({total_ret_pct:+.2f}%)")
    print(f"  Stock Positions Value: ₹{portfolio_val:,.2f}")
    print(f"  Cash Buffer:           ₹{cash:,.2f}")
    print(f"  Nifty 50 Return:       {nifty_ret_pct:+.2f}%  (^NSEI: {nifty_level:,.2f})")
    print(f"  Net Alpha Generated:   {alpha_sign} {alpha_pct:+.2f}%")
    print(f"  Rebalance Cycle:       Day {cycle_day} of 20 ({20 - cycle_day} trading days left in cycle)")
    print("-" * 80)

    # Holdings Table
    print("\n📊 CURRENT OPEN HOLDINGS (10-Stock Basket)")
    print("-" * 80)
    cols = ["ticker", "qty", "entry_price", "allocated_capital", "pred_prob"]
    formatted = holdings_df[cols].copy()
    formatted.columns = ["Ticker", "Qty", "Entry Price (₹)", "Allocated (₹)", "Model Score"]
    print(formatted.to_string(index=False))
    print("-" * 80)

    # Recent NAV History
    if len(nav_df) > 1:
        print("\n📈 RECENT NAV HISTORY (Last 5 Days)")
        print("-" * 80)
        h_cols = ["date", "total_nav", "total_return_pct", "nifty_return_pct", "excess_alpha_pct"]
        print(nav_df[h_cols].tail(5).to_string(index=False))
        print("-" * 80)

    print("\nℹ️  Automated Status: Background service is active (runs at 16:30 IST or upon waking).")
    print("   Run `./view_dashboard.sh --live` to force an immediate market price lookup.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    live_flag = ("--live" in sys.argv) or ("-l" in sys.argv)
    display_dashboard(live_refresh=live_flag)

# Live Automated Paper Trading System
### Cross-Sectional Nifty 50 ML Alpha Strategy

This folder manages **live paper trading starting today (2026-10-22)** with simulated execution marked to real market prices.

---

## Quick Start

### 1. View Current Performance & Holdings
At any time, run:
```bash
./view_dashboard.sh
# or
python3 dashboard.py
```
This shows:
- Starting Capital vs Current NAV
- Real-time P&L (₹ and %)
- Comparison against Nifty 50 (`^NSEI`)
- Day count in the current 20-day rebalance cycle
- Individual stock holdings and allocations

### 2. Run Daily Update / Mark-to-Market
Every trading day after market close (e.g., 4:00 PM IST):
```bash
./run_daily.sh
# or
python3 paper_trader.py
```
- Fetches live closing prices for all held positions + Nifty 50.
- Appends today's NAV and alpha to `ledger/daily_nav_history.csv`.
- Automatically executes a rebalance when 20 trading days have elapsed.

---

## Ledger Files (`./ledger/`)
All runtime state and logs are stored locally under `./ledger/` (gitignored):
* `holdings.csv` — Currently open positions, entry prices, quantities, and model confidence scores.
* `trade_log.csv` — Complete append-only audit trail of every BUY and SELL order with cash flows.
* `daily_nav_history.csv` — Time-series of daily portfolio NAV, index levels, returns, and excess alpha.
* `cash.json` — Current cash balance.

---

## Daily Automation (Crontab)
To make this run automatically every weekday at 4:30 PM IST (after market close):

1. Open your crontab:
   ```bash
   crontab -e
   ```
2. Add this line (replace `<path-to-repo>` with your local clone path):
   ```bash
   30 16 * * 1-5 <path-to-repo>/paper_trading/run_daily.sh >> <path-to-repo>/paper_trading/ledger/cron.log 2>&1
   ```

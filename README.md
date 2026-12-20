# Cross-Sectional ML Alpha Strategy & Paper Trading Engine

A quantitative research and paper-trading system that predicts cross-sectional relative outperformance across the Nifty 50 universe using regularized LightGBM, validated through rolling walk-forward folds.

---

## Architecture & Workflow

1. **Constituent History Reconstruction (`generate_constituents_history.py`)**:
   - Reconstructs timestamped constituent change events for the Nifty 50 index from 2015 to 2026 (23 reconstitution snapshots, 82 distinct tickers).
   - Prevents survivorship bias by tracking exact membership intervals `(ticker, valid_from, valid_to)`.

2. **Point-in-Time Panel Builder (`build_point_in_time_panel.py`)**:
   - Pulls historical OHLCV data using `yfinance` for all current and historical constituents + benchmark (`^NSEI`).
   - Computes 10 technical, momentum, and volatility features (`roc_5`, `roc_21`, `sma_20_ratio`, `rsi_14`, `volume_ratio`, Bollinger band indicators, `avg_traded_value_20`, `realized_vol_20`).
   - Computes 20-day forward excess return relative to Nifty 50: `fwd_excess_return = fwd_return - fwd_benchmark_return`.
   - Produces `panel_dataset.parquet` (135k+ rows across 72 tickers from 2015 to 2026).

3. **Walk-Forward Model Training & Backtesting (`train_and_backtest_ranker.py`)**:
   - Classifies stocks into the **top decile** ($\ge 90^{\text{th}}$ percentile) of forward excess return using depth-constrained LightGBM.
   - Evaluated across **21 walk-forward rolling folds** (18-month train, 6-month test rolling forward) over 10.22 years (2016--2026).
   - Filters out the bottom 10% least liquid stocks and top 10% most volatile stocks before portfolio selection.
   - Equal-weights the top 10 ranked stocks over 126 clean 20-day rebalances with realistic turnover friction (0.15%).
   - Performance: 15.90% CAGR vs 10.58% Nifty 50 (+5.32% annualized alpha), 57.9% win rate, 4.52x cumulative growth.

4. **Multi-Period Rolling Analysis (`multi_period_rolling_analysis.py`)**:
   - Evaluates rolling 3-year performance horizons across the 10-year backtest.
   - Results in `multi_period_verified_results.csv`: Mean Strategy CAGR **18.23% vs. 12.64% Nifty 50** (+5.58% mean annualized alpha, 58.3% win rate across all 8 periods).

5. **Robustness & Slippage Stress-Testing (`robustness_check.py`)**:
   - Multi-seed validation (seeds: 42, 7, 123, 2024, 99) across 3 transaction cost tiers (0.15%, 0.30%, 0.50%).
   - Confirms alpha persistence under aggressive friction assumptions (results in `robustness_check_results.csv`).

6. **Automated Paper Trading Engine (`paper_trade_ranker.py` & `paper_trading/`)**:
   - Simulates live execution of an INR 10 Lakh portfolio.
   - Daily automated mark-to-market accounting via `yfinance` live pricing.
   - Stateful ledger tracking in `./paper_ledger/` and `./paper_trading/ledger/` (both intentionally gitignored so live logs/state stay local).
   - Built-in data hygiene: staleness alerts (>5 days) and missing-price guardrails.

---

## Setup & Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. (Optional) Recompute constituents_history.csv (already included)
python generate_constituents_history.py

# 2. Build the point-in-time panel dataset (~14 MB, gitignored)
python build_point_in_time_panel.py

# 3. Run walk-forward backtest, rolling analysis, and robustness checks
python train_and_backtest_ranker.py
python multi_period_rolling_analysis.py
python robustness_check.py
```

### Optional: Upstream `index-constituents` Patch
The third-party reference repo [`yfiua/index-constituents`](https://github.com/yfiua/index-constituents) is excluded from Git. To reproduce the local Nifty 50-focused modification to `get-constituents-historical.py`:

```bash
git clone https://github.com/yfiua/index-constituents.git
cd index-constituents
git checkout 892385422a6710614a764fe9ce3f37c8da2e9aee
git apply ../patches/index-constituents-nifty50.patch
```

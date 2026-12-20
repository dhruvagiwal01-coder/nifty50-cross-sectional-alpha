"""
Phase 2: Train a cross-sectional "top-decile" classifier on the point-in-time
panel from Phase 1, validate it with walk-forward folds (not a single
train/test split — see the lesson from the single-stock backtest overfitting
issue), and backtest a filtered top-N portfolio built from its predictions.

Requires: pip install lightgbm --break-system-packages
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt

# ==============================================================
# CONFIG
# ==============================================================
PANEL_FILE = "panel_dataset.parquet"
FEATURE_COLS = [
    'roc_5', 'roc_21', 'sma_20_ratio', 'rsi_14', 'volume_ratio',
    'dist_from_upper', 'dist_from_lower', 'band_width',
    'avg_traded_value_20', 'realized_vol_20'
]
TOP_DECILE_PCT = 0.90          # top 10% of that day's cross-sectional fwd_excess_return
PORTFOLIO_SIZE = 10            # number of names held after each rebalance
REBALANCE_EVERY_N_DAYS = 20    # matches FORWARD_RETURN_DAYS used to build the label — don't change one without the other
TRAIN_WINDOW_MONTHS = 18
TEST_WINDOW_MONTHS = 6
TRADING_COST_PCT = 0.0015
LIQUIDITY_PCT_FLOOR = 0.10     # drop the least-liquid 10% of names each rebalance date
MAX_VOL_PCT = 0.90             # drop the most volatile 10% of names each rebalance date

# ==============================================================
# 1. Load panel, build the cross-sectional label
# ==============================================================
panel = pd.read_parquet(PANEL_FILE)
panel['date'] = pd.to_datetime(panel['date'])
panel = panel.sort_values(['date', 'ticker']).reset_index(drop=True)

labeled = panel.dropna(subset=['fwd_excess_return']).copy()
labeled['rank_pct'] = labeled.groupby('date')['fwd_excess_return'].rank(pct=True)
labeled['is_top_decile'] = (labeled['rank_pct'] >= TOP_DECILE_PCT).astype(int)

print(f"Trainable rows: {len(labeled)} across {labeled['date'].nunique()} dates")
print(f"Avg stocks per date: {labeled.groupby('date').size().mean():.1f}")
print(f"Positive rate (top decile): {labeled['is_top_decile'].mean() * 100:.2f}%")

# ==============================================================
# 2. Walk-forward folds: train on a rolling window, test on the
#    period right after, roll forward. Multiple independent
#    out-of-sample periods instead of one static split.
# ==============================================================
all_dates = sorted(labeled['date'].unique())
history_start, history_end = all_dates[0], all_dates[-1]

folds = []
train_start = history_start
while True:
    train_end = train_start + pd.DateOffset(months=TRAIN_WINDOW_MONTHS)
    test_end = train_end + pd.DateOffset(months=TEST_WINDOW_MONTHS)
    if train_end >= history_end:
        break
    folds.append((train_start, train_end, min(test_end, history_end)))
    train_start = train_start + pd.DateOffset(months=TEST_WINDOW_MONTHS)

print(f"\n{len(folds)} walk-forward folds:")
for f in folds:
    print(f"  train [{f[0].date()} .. {f[1].date()})  ->  test [{f[1].date()} .. {f[2].date()})")

if not folds:
    raise SystemExit("Not enough history for even one walk-forward fold — shorten "
                      "TRAIN_WINDOW_MONTHS/TEST_WINDOW_MONTHS or check panel date range.")

# ==============================================================
# 3. Walk the folds: train, predict, diagnose signal quality,
#    rebalance a filtered top-N portfolio with clean, non-overlapping
#    step intervals (every REBALANCE_EVERY_N_DAYS trading days).
# ==============================================================
fold_diagnostics = []
test_predictions = []

for train_start, train_end, test_end in folds:
    train_df = labeled[(labeled['date'] >= train_start) & (labeled['date'] < train_end)]
    test_df = labeled[(labeled['date'] >= train_end) & (labeled['date'] < test_end)].copy()
    if train_df.empty or test_df.empty:
        continue

    model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        is_unbalance=True, random_state=42, verbosity=-1
    )
    model.fit(train_df[FEATURE_COLS], train_df['is_top_decile'])

    test_probs = model.predict_proba(test_df[FEATURE_COLS])[:, 1]
    test_df['pred_prob'] = test_probs

    fold_diagnostics.append({
        "test_start": train_end.date(), "test_end": test_end.date(),
        "mean_prob": test_probs.mean(), "std_prob": test_probs.std(),
        "n_test_rows": len(test_df)
    })
    test_predictions.append(test_df)

all_test_df = pd.concat(test_predictions, ignore_index=True)
all_test_dates = sorted(all_test_df['date'].unique())

# Clean non-overlapping rebalance dates across all test periods (prevents fold-boundary overlap)
rebalance_dates = all_test_dates[::REBALANCE_EVERY_N_DAYS]

equity = [1.0]
equity_dates = [rebalance_dates[0]]
prev_holdings = set()
trade_log = []

for rdate in rebalance_dates:
    day_df = all_test_df[all_test_df['date'] == rdate]
    if day_df.empty:
        continue

    liq_cutoff = day_df['avg_traded_value_20'].quantile(LIQUIDITY_PCT_FLOOR)
    vol_cutoff = day_df['realized_vol_20'].quantile(MAX_VOL_PCT)
    eligible = day_df[(day_df['avg_traded_value_20'] >= liq_cutoff) &
                       (day_df['realized_vol_20'] <= vol_cutoff)]
    if len(eligible) < PORTFOLIO_SIZE:
        eligible = day_df  # not enough passed the filter — fall back to the full set

    picks = eligible.sort_values('pred_prob', ascending=False).head(PORTFOLIO_SIZE)
    holdings = set(picks['ticker'])

    turnover = 1.0 if not prev_holdings else len(holdings - prev_holdings) / PORTFOLIO_SIZE
    cost = turnover * TRADING_COST_PCT

    period_excess_return = picks['fwd_excess_return'].mean() / 100.0
    period_return_after_cost = period_excess_return - cost

    equity.append(equity[-1] * (1 + period_return_after_cost))
    equity_dates.append(rdate)
    trade_log.append({
        "date": rdate, "holdings": sorted(holdings), "turnover": round(turnover, 2),
        "period_excess_return_pct": round(period_excess_return * 100, 3),
        "period_return_after_cost_pct": round(period_return_after_cost * 100, 3)
    })
    prev_holdings = holdings

# ==============================================================
# 4. Report
# ==============================================================
diag_df = pd.DataFrame(fold_diagnostics)
print("\n" + "=" * 70)
print("PER-FOLD SIGNAL DIAGNOSTIC")
print("=" * 70)
print(diag_df.to_string(index=False))
if (diag_df['std_prob'] < 0.03).any():
    print("⚠️ One or more folds have very low prediction std — weak signal that fold.")

equity_series = pd.Series(equity, index=pd.to_datetime(equity_dates))
trades_df = pd.DataFrame(trade_log)

total_periods = len(trades_df)
win_rate = (trades_df['period_return_after_cost_pct'] > 0).mean() * 100 if total_periods else 0
avg_period_return = trades_df['period_return_after_cost_pct'].mean() if total_periods else 0
avg_turnover = trades_df['turnover'].mean() if total_periods else 0
running_max = equity_series.cummax()
max_drawdown = ((equity_series - running_max) / running_max).min() * 100

years = (equity_series.index[-1] - equity_series.index[0]).days / 365.25
cagr_excess = (equity_series.iloc[-1] ** (1 / years) - 1) * 100 if years > 0 else float('nan')

print("\n" + "=" * 70)
print("WALK-FORWARD BACKTEST RESULT (all figures are EXCESS RETURN OVER NIFTY 50)")
print("=" * 70)
print(f"Rebalance periods:          {total_periods}")
print(f"Win rate (per period):      {win_rate:.2f}%")
print(f"Avg excess return/period:   {avg_period_return:.3f}%")
print(f"Avg turnover/rebalance:     {avg_turnover * 100:.1f}%")
print(f"Cumulative growth of ₹1:    ₹{equity_series.iloc[-1]:.4f}  (in excess-return space)")
print(f"Annualized excess return:   {cagr_excess:.2f}%")
print(f"Max drawdown (excess):      {max_drawdown:.2f}%")
print("=" * 70)
print("\nNote: this tracks EXCESS return over the Nifty 50 index, not absolute portfolio")
print("value — a flat line at 1.0 means 'matched the index exactly'; above 1.0 means")
print("the strategy beat Nifty 50 by that much, compounded, net of the modeled costs.")

plt.figure(figsize=(12, 6))
plt.plot(equity_series.index, equity_series.values, color='green', linewidth=2)
plt.axhline(1.0, color='gray', linestyle='--', alpha=0.6, label='Nifty 50 (breakeven line)')
plt.title('Walk-Forward Cross-Sectional Strategy: Cumulative Excess Return vs Nifty 50', fontsize=12, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Growth of ₹1 (excess-return space)')
plt.legend()
plt.grid(True, alpha=0.2)
plt.show()

trades_df.to_csv("rebalance_trade_log.csv", index=False)
print("\n✅ Full rebalance-by-rebalance trade log saved to rebalance_trade_log.csv")

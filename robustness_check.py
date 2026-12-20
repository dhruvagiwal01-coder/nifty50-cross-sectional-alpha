"""
Robustness check for train_and_backtest_ranker.py's result: reruns the exact
same walk-forward pipeline across multiple random seeds and multiple trading
cost assumptions, to see whether the ~13% annualized excess return holds up
or evaporates under small, reasonable perturbations. A result that only
survives one specific seed/cost combination is a warning sign, same lesson
as the single-stock confidence-threshold episode.

Requires: pip install lightgbm --break-system-packages
Run this after train_and_backtest_ranker.py has produced panel_dataset.parquet.
"""

import pandas as pd
import numpy as np
import lightgbm as lgb

PANEL_FILE = "panel_dataset.parquet"
FEATURE_COLS = [
    'roc_5', 'roc_21', 'sma_20_ratio', 'rsi_14', 'volume_ratio',
    'dist_from_upper', 'dist_from_lower', 'band_width',
    'avg_traded_value_20', 'realized_vol_20'
]
TOP_DECILE_PCT = 0.90
PORTFOLIO_SIZE = 10
REBALANCE_EVERY_N_DAYS = 20
TRAIN_WINDOW_MONTHS = 18
TEST_WINDOW_MONTHS = 6
LIQUIDITY_PCT_FLOOR = 0.10
MAX_VOL_PCT = 0.90

SEEDS_TO_TRY = [42, 7, 123, 2024, 99]
COST_ASSUMPTIONS_PCT = [0.0015, 0.0030, 0.0050]  # 0.15% (original), 0.30%, 0.50% round-trip realism check


def run_backtest(labeled, folds, random_state, trading_cost_pct):
    test_predictions = []

    for train_start, train_end, test_end in folds:
        train_df = labeled[(labeled['date'] >= train_start) & (labeled['date'] < train_end)]
        test_df = labeled[(labeled['date'] >= train_end) & (labeled['date'] < test_end)].copy()
        if train_df.empty or test_df.empty:
            continue

        model = lgb.LGBMClassifier(
            n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            is_unbalance=True, random_state=random_state, verbosity=-1
        )
        model.fit(train_df[FEATURE_COLS], train_df['is_top_decile'])
        test_df['pred_prob'] = model.predict_proba(test_df[FEATURE_COLS])[:, 1]
        test_predictions.append(test_df)

    all_test_df = pd.concat(test_predictions, ignore_index=True)
    all_test_dates = sorted(all_test_df['date'].unique())
    rebalance_dates = all_test_dates[::REBALANCE_EVERY_N_DAYS]

    equity = [1.0]
    prev_holdings = set()
    period_returns = []

    for rdate in rebalance_dates:
        day_df = all_test_df[all_test_df['date'] == rdate]
        if day_df.empty:
            continue

        liq_cutoff = day_df['avg_traded_value_20'].quantile(LIQUIDITY_PCT_FLOOR)
        vol_cutoff = day_df['realized_vol_20'].quantile(MAX_VOL_PCT)
        eligible = day_df[(day_df['avg_traded_value_20'] >= liq_cutoff) & (day_df['realized_vol_20'] <= vol_cutoff)]
        if len(eligible) < PORTFOLIO_SIZE:
            eligible = day_df

        picks = eligible.sort_values('pred_prob', ascending=False).head(PORTFOLIO_SIZE)
        holdings = set(picks['ticker'])
        turnover = 1.0 if not prev_holdings else len(holdings - prev_holdings) / PORTFOLIO_SIZE
        period_return = picks['fwd_excess_return'].mean() / 100.0 - turnover * trading_cost_pct
        equity.append(equity[-1] * (1 + period_return))
        period_returns.append(period_return)
        prev_holdings = holdings

    return equity[-1], period_returns


# ---- load panel once, build folds once (identical to the main script) ----
panel = pd.read_parquet(PANEL_FILE)
panel['date'] = pd.to_datetime(panel['date'])
labeled = panel.dropna(subset=['fwd_excess_return']).copy()
labeled['rank_pct'] = labeled.groupby('date')['fwd_excess_return'].rank(pct=True)
labeled['is_top_decile'] = (labeled['rank_pct'] >= TOP_DECILE_PCT).astype(int)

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

# ---- grid over seeds x costs ----
results = []
for cost in COST_ASSUMPTIONS_PCT:
    for seed in SEEDS_TO_TRY:
        final_equity, period_returns = run_backtest(labeled, folds, seed, cost)
        win_rate = np.mean([r > 0 for r in period_returns]) * 100
        results.append({
            "cost_pct": cost * 100, "seed": seed,
            "final_growth_of_1": round(final_equity, 4),
            "win_rate_pct": round(win_rate, 1),
            "n_periods": len(period_returns)
        })
        print(f"cost={cost*100:.2f}%  seed={seed:5d}  ->  final=₹{final_equity:.4f}  win_rate={win_rate:.1f}%")

results_df = pd.DataFrame(results)
print("\n" + "=" * 70)
print("SUMMARY BY COST ASSUMPTION (across all seeds)")
print("=" * 70)
summary = results_df.groupby("cost_pct")["final_growth_of_1"].agg(["mean", "std", "min", "max"])
print(summary.to_string())

print("\n" + "=" * 70)
print("SUMMARY BY SEED (across all cost assumptions)")
print("=" * 70)
summary2 = results_df.groupby("seed")["final_growth_of_1"].agg(["mean", "std", "min", "max"])
print(summary2.to_string())

results_df.to_csv("robustness_check_results.csv", index=False)
print("\n✅ Full grid saved to robustness_check_results.csv")
print("\nWhat to look for: if final_growth_of_1 stays comfortably above 1.0 across")
print("every seed at the ORIGINAL 0.15% cost, that's a good sign. If it collapses")
print("toward or below 1.0 at 0.30-0.50% costs, the edge may not survive real-world")
print("frictions. If it swings wildly across seeds at the SAME cost, the result is")
print("less about genuine skill and more about which random model happened to be fit.")

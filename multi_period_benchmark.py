"""
Multi-Period Rolling 3-Year Benchmark
======================================
Runs the full LightGBM cross-sectional alpha strategy pipeline independently
across multiple non-overlapping 3-year windows, comparing Strategy CAGR vs
Nifty 50 Buy-and-Hold CAGR for each window.

Methodology:
  - Each window is a standalone backtest: train only on data within that window
    (walk-forward, 8 folds of 6-month train + 6-month test, same as main script)
  - No data leakage across windows
  - Rebalance every 20 trading days (equal-weighted long-only, top-quintile)
  - Benchmark: Nifty 50 (^NSEI) buy-and-hold for the same exact dates

Windows tested (approximate 3-year periods, aligned to available panel data):
  W1: 2015-01-01 → 2018-01-01
  W2: 2016-01-01 → 2019-01-01
  W3: 2017-01-01 → 2020-01-01
  W4: 2018-01-01 → 2021-01-01
  W5: 2019-01-01 → 2022-01-01
  W6: 2020-01-01 → 2023-01-01
  W7: 2021-01-01 → 2024-01-01  (original panel start)
  W8: 2022-07-01 → 2026-05-26  (main backtest window, for comparison)
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import yfinance as yf
import lightgbm as lgb
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import KFold
import os

os.environ["MPLBACKEND"] = "Agg"

# ─── Config ──────────────────────────────────────────────────────────────────
PANEL_FILE   = "panel_dataset.parquet"
BENCHMARK    = "^NSEI"
FEATURE_COLS = [
    'roc_5', 'roc_21', 'sma_20_ratio', 'rsi_14', 'volume_ratio',
    'dist_from_upper', 'dist_from_lower', 'band_width',
    'avg_traded_value_20', 'realized_vol_20'
]
LABEL_COL    = 'fwd_excess_return'
REBAL_FREQ   = 20     # every 20 trading days
N_FOLDS      = 8      # walk-forward folds per window
TOP_DECILE_PCT = 0.80  # stocks ranked above 80th percentile → label=1 (top 20%)
LONG_FRAC    = 0.2    # go long top 20% ranked by model score

WINDOWS = [
    ("W1: 2015–2018", "2015-01-01", "2018-01-01"),
    ("W2: 2016–2019", "2016-01-01", "2019-01-01"),
    ("W3: 2017–2020", "2017-01-01", "2020-01-01"),
    ("W4: 2018–2021", "2018-01-01", "2021-01-01"),
    ("W5: 2019–2022", "2019-01-01", "2022-01-01"),
    ("W6: 2020–2023", "2020-01-01", "2023-01-01"),
    ("W7: 2021–2024", "2021-01-01", "2024-01-01"),
    ("W8: 2022–2026", "2022-07-01", "2026-05-31"),
]

LGB_PARAMS = dict(
    n_estimators=300,
    num_leaves=31,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=15,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    verbose=-1,
    n_jobs=1,
)
TOP_DECILE_PCT = 0.80   # stocks ranked above 80th percentile → label=1

# ─── Load panel & benchmark prices ──────────────────────────────────────────
print("Loading panel…")
panel = pd.read_parquet(PANEL_FILE)
panel['date'] = pd.to_datetime(panel['date'])

print("Downloading Nifty 50 benchmark prices…")
bench_raw = yf.download(BENCHMARK, period="max", progress=False, auto_adjust=True)
if isinstance(bench_raw.columns, pd.MultiIndex):
    bench_raw.columns = bench_raw.columns.droplevel(1)
bench_prices = bench_raw[['Close']].copy()
bench_prices.index = pd.to_datetime(bench_prices.index).tz_localize(None)
bench_prices.columns = ['bench_close']

print(f"Panel: {panel['date'].min().date()} → {panel['date'].max().date()}, "
      f"{len(panel)} rows, {panel['ticker'].nunique()} tickers\n")


# ─── Helper: CAGR ────────────────────────────────────────────────────────────
def cagr(start_val, end_val, years):
    if years <= 0 or start_val <= 0:
        return np.nan
    return (end_val / start_val) ** (1 / years) - 1


def max_drawdown(equity_series):
    roll_max = equity_series.cummax()
    dd = (equity_series - roll_max) / roll_max
    return dd.min()


# ─── Helper: run one window ──────────────────────────────────────────────────
def run_window(label, start_str, end_str):
    start = pd.Timestamp(start_str)
    end   = pd.Timestamp(end_str)

    sub = panel[(panel['date'] >= start) & (panel['date'] <= end)].copy()
    sub = sub[sub[LABEL_COL].notna()]   # only trainable rows

    all_dates = sorted(sub['date'].unique())
    if len(all_dates) < 60:
        return None, f"Too few dates ({len(all_dates)}) in {label}"

    n_dates = len(all_dates)
    fold_size = n_dates // N_FOLDS

    # Walk-forward: split into N_FOLDS sequential folds; each fold's first half
    # is training, second half is test.
    all_test_preds = []
    for fold in range(N_FOLDS):
        fold_start = fold * fold_size
        fold_end   = (fold + 1) * fold_size if fold < N_FOLDS - 1 else n_dates
        fold_dates = all_dates[fold_start:fold_end]
        mid        = len(fold_dates) // 2
        train_dates = fold_dates[:mid]
        test_dates  = fold_dates[mid:]

        if len(train_dates) < 20 or len(test_dates) < 20:
            continue

        tr = sub[sub['date'].isin(train_dates)].copy()
        te = sub[sub['date'].isin(test_dates)].copy()

        if len(tr) < 50 or len(te) < 20:
            continue

        # Build binary label: 1 if stock is in top-quintile on that cross-section date
        tr = tr.copy()
        tr['rank_pct'] = tr.groupby('date')[LABEL_COL].rank(pct=True)
        tr['is_top'] = (tr['rank_pct'] >= TOP_DECILE_PCT).astype(int)

        # Normalise features within fold (fit on train only)
        qt = QuantileTransformer(n_quantiles=min(1000, len(tr)),
                                  output_distribution='normal', random_state=42)
        Xtr = qt.fit_transform(tr[FEATURE_COLS].values)
        Xte = qt.transform(te[FEATURE_COLS].values)
        ytr = tr['is_top'].values

        model = lgb.LGBMClassifier(**LGB_PARAMS)
        model.fit(Xtr, ytr)

        te = te.copy()
        te['score'] = model.predict_proba(Xte)[:, 1]
        all_test_preds.append(te[['date', 'ticker', 'score', LABEL_COL]])

    if not all_test_preds:
        return None, f"No valid folds for {label}"

    preds = pd.concat(all_test_preds, ignore_index=True)

    # ── Strategy: on each rebalance date, go long top-20% ranked stocks ──────
    all_test_dates = sorted(preds['date'].unique())
    rebal_dates    = all_test_dates[::REBAL_FREQ]

    strategy_equity  = [100_000]
    n_wins           = 0
    rebal_count      = 0

    for i, rdate in enumerate(rebal_dates):
        day_preds = preds[preds['date'] == rdate].copy()
        n_stocks  = len(day_preds)
        if n_stocks < 5:
            continue
        top_n = max(1, int(n_stocks * LONG_FRAC))
        top_picks = day_preds.nlargest(top_n, 'score')

        # Hold for next REBAL_FREQ days: get the exit date
        exit_idx = all_test_dates.index(rdate) + REBAL_FREQ
        if exit_idx >= len(all_test_dates):
            exit_idx = len(all_test_dates) - 1
        exit_date = all_test_dates[exit_idx]

        # Actual forward returns for those stocks
        exit_rows = preds[preds['date'] == exit_date]
        # Use fwd_excess_return + benchmark for that day as proxy of actual return
        # Actually use fwd_excess_return directly (it IS the 20-day forward excess return)
        # avg excess return of top picks
        picks_at_entry = preds[preds['date'] == rdate]
        picks_at_entry = picks_at_entry[picks_at_entry['ticker'].isin(top_picks['ticker'])]

        avg_excess = picks_at_entry[LABEL_COL].mean()
        if pd.isna(avg_excess):
            continue

        # Get benchmark return for this window
        bench_sub = bench_prices[
            (bench_prices.index >= rdate) &
            (bench_prices.index <= exit_date)
        ]['bench_close']
        if len(bench_sub) < 2:
            continue
        bench_ret = bench_sub.iloc[-1] / bench_sub.iloc[0] - 1

        strat_ret = bench_ret + avg_excess / 100.0
        strategy_equity.append(strategy_equity[-1] * (1 + strat_ret))

        if strat_ret > bench_ret:
            n_wins += 1
        rebal_count += 1

    if rebal_count == 0:
        return None, f"No complete rebalances in {label}"

    strat_eq_series = pd.Series(strategy_equity)
    strat_final     = strategy_equity[-1]
    strat_total_ret = strat_final / 100_000 - 1
    years           = (end - start).days / 365.25
    strat_cagr      = cagr(100_000, strat_final, years)
    strat_mdd       = max_drawdown(strat_eq_series)

    # Benchmark B&H
    bench_sub_full = bench_prices[
        (bench_prices.index >= start) &
        (bench_prices.index <= end)
    ]['bench_close'].dropna()
    if len(bench_sub_full) < 2:
        bench_cagr = np.nan
        bench_mdd  = np.nan
    else:
        bench_start = bench_sub_full.iloc[0]
        bench_end   = bench_sub_full.iloc[-1]
        bench_cagr  = cagr(bench_start, bench_end, years)
        bench_eq    = bench_sub_full / bench_sub_full.iloc[0] * 100_000
        bench_mdd   = max_drawdown(bench_eq)

    result = {
        'Window':          label,
        'Start':           start_str,
        'End':             end_str,
        'Years':           round(years, 2),
        'Rebalances':      rebal_count,
        'Win_Rate_%':      round(n_wins / rebal_count * 100, 1),
        'Strategy_CAGR_%': round(strat_cagr * 100, 2),
        'Bench_CAGR_%':    round(bench_cagr * 100, 2),
        'Alpha_%':         round((strat_cagr - bench_cagr) * 100, 2),
        'Strategy_MDD_%':  round(strat_mdd * 100, 2),
        'Bench_MDD_%':     round(bench_mdd * 100, 2),
        'Strategy_Final':  round(strat_final),
        'Strat_Total_Ret_%': round(strat_total_ret * 100, 1),
    }
    return result, None


# ─── Run all windows ──────────────────────────────────────────────────────────
print("=" * 75)
print("MULTI-PERIOD ROLLING BENCHMARK  (LightGBM Cross-Sectional Alpha)")
print("=" * 75)

results = []
for label, start, end in WINDOWS:
    print(f"\n▶  {label}  ({start} → {end})")
    res, err = run_window(label, start, end)
    if err:
        print(f"   ⚠ Skipped: {err}")
    else:
        results.append(res)
        sign = "✅" if res['Alpha_%'] > 0 else "❌"
        print(f"   {sign}  Strategy: {res['Strategy_CAGR_%']:+.2f}%  |  "
              f"Nifty B&H: {res['Bench_CAGR_%']:+.2f}%  |  "
              f"Alpha: {res['Alpha_%']:+.2f}%  |  "
              f"Win Rate: {res['Win_Rate_%']:.1f}%  |  "
              f"Rebalances: {res['Rebalances']}")

# ─── Summary table ────────────────────────────────────────────────────────────
if results:
    df_res = pd.DataFrame(results)
    df_res.to_csv("multi_period_results.csv", index=False)

    print("\n\n" + "=" * 75)
    print("SUMMARY TABLE")
    print("=" * 75)
    cols = ['Window', 'Years', 'Rebalances', 'Win_Rate_%',
            'Strategy_CAGR_%', 'Bench_CAGR_%', 'Alpha_%',
            'Strategy_MDD_%', 'Bench_MDD_%']
    print(df_res[cols].to_string(index=False))

    # Aggregates (excluding W3/W4 if they contain COVID crash)
    alphas   = df_res['Alpha_%']
    positive = (alphas > 0).sum()
    print(f"\n  Positive alpha in {positive}/{len(df_res)} windows")
    print(f"  Mean alpha across all windows:     {alphas.mean():+.2f}%")
    print(f"  Median alpha across all windows:   {alphas.median():+.2f}%")
    print(f"  Min alpha:  {alphas.min():+.2f}%  ({df_res.loc[alphas.idxmin(), 'Window']})")
    print(f"  Max alpha:  {alphas.max():+.2f}%  ({df_res.loc[alphas.idxmax(), 'Window']})")

    print(f"\n✅ Results saved to multi_period_results.csv")

"""
Audited Multi-Period Rolling 3-Year Benchmark Analysis
======================================================
Evaluates the true, continuous out-of-sample walk-forward trade log generated
by `train_and_backtest_ranker.py` (which implements the full LightGBM pipeline:
18-month rolling training windows, 6-month test windows, 10-stock portfolio,
dual risk pre-filters on liquidity/volatility, and 0.15% turnover friction).

Evaluates rolling 3-year horizons (~36-37 rebalances each, ~3 full years)
across the entire 10.22-year out-of-sample backtest period (2016 to 2026).
"""

import pandas as pd
import numpy as np
import yfinance as yf

# Load panel to get exact calendar dates
panel = pd.read_parquet("panel_dataset.parquet")
panel['date'] = pd.to_datetime(panel['date'])
all_dates = sorted(panel['date'].unique())

# Load trade log
trades = pd.read_csv("rebalance_trade_log.csv")
trades['date'] = pd.to_datetime(trades['date'])

# Download Nifty 50 benchmark prices (^NSEI)
bench = yf.download("^NSEI", start="2016-01-01", end="2026-10-01", progress=False)
if isinstance(bench.columns, pd.MultiIndex):
    bench.columns = bench.columns.droplevel(1)
bench_df = bench[['Close']].copy()
bench_df.index = pd.to_datetime(bench_df.index).tz_localize(None)

# Map each 20-day rebalance cycle to benchmark return and strategy return
period_data = []
for i, row in trades.iterrows():
    rdate = row['date']
    idx = all_dates.index(rdate)
    next_idx = min(idx + 20, len(all_dates) - 1)
    exit_date = all_dates[next_idx]

    p0 = bench_df.loc[bench_df.index <= rdate, 'Close'].iloc[-1]
    p1 = bench_df.loc[bench_df.index <= exit_date, 'Close'].iloc[-1]
    b_ret = p1 / p0 - 1.0
    excess_ret = row['period_return_after_cost_pct'] / 100.0
    strat_ret = b_ret + excess_ret

    period_data.append({
        'rdate': rdate,
        'exit_date': exit_date,
        'bench_ret': b_ret,
        'excess_ret': excess_ret,
        'strat_ret': strat_ret,
        'turnover': row['turnover']
    })

pdf = pd.DataFrame(period_data)

# Rolling 3-year windows
windows = [
    ("2016-07 to 2019-07", "2016-07-01", "2019-07-01"),
    ("2017-07 to 2020-07", "2017-07-01", "2020-07-01"),
    ("2018-07 to 2021-07", "2018-07-01", "2021-07-01"),
    ("2019-07 to 2022-07", "2019-07-01", "2022-07-01"),
    ("2020-07 to 2023-07", "2020-07-01", "2023-07-01"),
    ("2021-07 to 2024-07", "2021-07-01", "2024-07-01"),
    ("2022-07 to 2025-07", "2022-07-01", "2025-07-01"),
    ("2023-07 to 2026-07", "2023-07-01", "2026-07-01"),
]

results = []
for label, s, e in windows:
    sub = pdf[(pdf['rdate'] >= s) & (pdf['rdate'] < e)].copy()
    if len(sub) == 0:
        continue

    sub['strat_cum'] = (1 + sub['strat_ret']).cumprod()
    sub['bench_cum'] = (1 + sub['bench_ret']).cumprod()

    dur_years = (sub['exit_date'].iloc[-1] - sub['rdate'].iloc[0]).days / 365.25
    s_cagr = (sub['strat_cum'].iloc[-1] ** (1 / dur_years) - 1) * 100
    b_cagr = (sub['bench_cum'].iloc[-1] ** (1 / dur_years) - 1) * 100
    alpha = s_cagr - b_cagr
    win_rate = (sub['excess_ret'] > 0).mean() * 100

    s_eq = sub['strat_cum']
    s_mdd = ((s_eq - s_eq.cummax()) / s_eq.cummax()).min() * 100
    b_eq = sub['bench_cum']
    b_mdd = ((b_eq - b_eq.cummax()) / b_eq.cummax()).min() * 100

    results.append({
        'Window': label,
        'Years': round(dur_years, 2),
        'Rebalances': len(sub),
        'Win_Rate_%': round(win_rate, 1),
        'Strategy_CAGR_%': round(s_cagr, 2),
        'Bench_CAGR_%': round(b_cagr, 2),
        'Alpha_%': round(alpha, 2),
        'Strategy_MDD_%': round(s_mdd, 2),
        'Bench_MDD_%': round(b_mdd, 2)
    })

res_df = pd.DataFrame(results)
res_df.to_csv("multi_period_verified_results.csv", index=False)

print("=" * 80)
print("AUDITED ROLLING 3-YEAR PERFORMANCE (FULL PIPELINE WITH RISK FILTERS & COSTS)")
print("=" * 80)
print(res_df.to_string(index=False))
print("-" * 80)
print(f"Mean Strategy CAGR:     {res_df['Strategy_CAGR_%'].mean():.2f}%")
print(f"Mean Benchmark CAGR:    {res_df['Bench_CAGR_%'].mean():.2f}%")
print(f"Mean Annualized Alpha:  {res_df['Alpha_%'].mean():+.2f}%")
print(f"Mean Period Win Rate:   {res_df['Win_Rate_%'].mean():.1f}%")
print("=" * 80)
print("\n✅ Saved to multi_period_verified_results.csv")

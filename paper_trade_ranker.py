"""
Paper Trading Wrapper — Cross-Sectional Nifty 50 Ranker
=========================================================
Simulates live rebalancing of the top-decile ranker strategy from
train_and_backtest_ranker.py, using a local CSV ledger instead of a
real broker connection. NO REAL ORDERS ARE EVER PLACED — this is the
paper-trading step from PROJECT_SUMMARY.md's "next steps" list, built
in the same spirit as TitanTrader.py: holdings-aware, local state,
refuses to trade blind when data looks off.

--------------------------------------------------------------
HOW TO RUN THIS
--------------------------------------------------------------
1. Before each run, regenerate panel_dataset.parquet via the Phase 1
   pipeline (generate_constituents_history.py -> build_point_in_time_panel.py)
   so the feature/liquidity/volatility columns and the current Nifty 50
   universe are up to date. This script does NOT regenerate it itself.
2. Run this daily (e.g. via cron, after market close):
       python paper_trade_ranker.py
   - Most days: it just marks existing paper positions to market with
     live yfinance prices and appends a row to the equity curve.
   - Every REBALANCE_EVERY_N_DAYS trading days: it retrains on a fixed
     rolling window, re-ranks the current universe, fully liquidates
     the old paper book, and opens new positions.
3. All state lives in ./paper_ledger/ as plain CSVs:
     paper_holdings.csv      <- current open paper positions
     paper_trade_log.csv     <- append-only log of every buy/sell event
     paper_equity_curve.csv  <- NAV over time (one row per run)

--------------------------------------------------------------
SIMPLIFYING ASSUMPTIONS (read before trusting the numbers)
--------------------------------------------------------------
- Full liquidation + rebuild at every rebalance (no partial overlap
  kept), which keeps cash accounting simple. Your backtest's average
  turnover was already 71.9%, so this isn't a big distortion.
- Leftover cash from integer share rounding is treated as negligible
  and not separately tracked — fine for position sizes of ~₹1L+,
  would matter more for small paper capital.
- Model is retrained from scratch each rebalance on a fixed rolling
  TRAIN_WINDOW_MONTHS window (per your choice), not walk-forward folds
  — there's only one "now" in live trading, so folds collapse to this.
- "Today" = the latest date present in panel_dataset.parquet, not the
  OS clock date. If you haven't refreshed the panel, this script will
  warn you but will still run on stale data if you let it.

Requires: pip install lightgbm yfinance --break-system-packages
"""

import os
import pandas as pd
import lightgbm as lgb
import yfinance as yf

# ==============================================================
# CONFIG — kept in sync with train_and_backtest_ranker.py
# ==============================================================
PANEL_FILE = "panel_dataset.parquet"
FEATURE_COLS = [
    'roc_5', 'roc_21', 'sma_20_ratio', 'rsi_14', 'volume_ratio',
    'dist_from_upper', 'dist_from_lower', 'band_width',
    'avg_traded_value_20', 'realized_vol_20'
]
TOP_DECILE_PCT = 0.90
PORTFOLIO_SIZE = 10
REBALANCE_EVERY_N_DAYS = 20        # trading days, matches the label horizon
TRAIN_WINDOW_MONTHS = 18           # fixed rolling window (your choice, vs walk-forward)
LIQUIDITY_PCT_FLOOR = 0.10
MAX_VOL_PCT = 0.90
STARTING_CAPITAL = 1_000_000.0     # ₹10L paper capital — change freely
INDEX_TICKER = "^NSEI"             # Nifty 50 index level, for excess-return tracking
PANEL_STALENESS_WARNING_DAYS = 5

LEDGER_DIR = "paper_ledger"
HOLDINGS_FILE = os.path.join(LEDGER_DIR, "paper_holdings.csv")
TRADE_LOG_FILE = os.path.join(LEDGER_DIR, "paper_trade_log.csv")
EQUITY_CURVE_FILE = os.path.join(LEDGER_DIR, "paper_equity_curve.csv")

os.makedirs(LEDGER_DIR, exist_ok=True)

HOLDINGS_COLUMNS = ["ticker", "entry_date", "entry_price", "qty", "entry_nifty_level", "pred_prob"]


# ==============================================================
# LEDGER I/O — all local CSV, nothing touches a broker
# ==============================================================
def load_holdings():
    if not os.path.exists(HOLDINGS_FILE):
        return pd.DataFrame(columns=HOLDINGS_COLUMNS)
    return pd.read_csv(HOLDINGS_FILE, parse_dates=["entry_date"])


def save_holdings(df):
    df.to_csv(HOLDINGS_FILE, index=False)


def append_trade_log(rows):
    if not rows:
        return
    df_new = pd.DataFrame(rows)
    df_new.to_csv(TRADE_LOG_FILE, mode="a", header=not os.path.exists(TRADE_LOG_FILE), index=False)


def append_equity_curve(row):
    df_new = pd.DataFrame([row])
    df_new.to_csv(EQUITY_CURVE_FILE, mode="a", header=not os.path.exists(EQUITY_CURVE_FILE), index=False)


def last_rebalance_date():
    if not os.path.exists(TRADE_LOG_FILE):
        return None
    log = pd.read_csv(TRADE_LOG_FILE, parse_dates=["date"])
    buys = log[log["action"] == "BUY"]
    return buys["date"].max() if not buys.empty else None


# ==============================================================
# LIVE PRICES — direct from yfinance, same source TitanTrader.py uses
# ==============================================================
def fetch_live_prices(tickers):
    """Returns ({ticker: latest_close}, [tickers_that_failed]).
    Deliberately does NOT zero-fill failures — the caller decides what
    to do, same 'don't trade blind on missing data' instinct as
    TitanTrader.py's holdings check."""
    prices, failed = {}, []
    for t in tickers:
        try:
            hist = yf.download(t, period="5d", progress=False)
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.droplevel(1)
            if hist.empty:
                failed.append(t)
                continue
            prices[t] = float(hist["Close"].iloc[-1])
        except Exception:
            failed.append(t)
    return prices, failed


def fetch_index_level():
    try:
        hist = yf.download(INDEX_TICKER, period="5d", progress=False)
        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = hist.columns.droplevel(1)
        return float(hist["Close"].iloc[-1]) if not hist.empty else None
    except Exception:
        return None


# ==============================================================
# MODEL — same hyperparameters as train_and_backtest_ranker.py,
# retrained fresh each rebalance on a fixed rolling window
# ==============================================================
def train_ranker(panel, asof_date):
    labeled = panel.dropna(subset=["fwd_excess_return"]).copy()
    labeled["rank_pct"] = labeled.groupby("date")["fwd_excess_return"].rank(pct=True)
    labeled["is_top_decile"] = (labeled["rank_pct"] >= TOP_DECILE_PCT).astype(int)

    window_start = asof_date - pd.DateOffset(months=TRAIN_WINDOW_MONTHS)
    train_df = labeled[(labeled["date"] >= window_start) & (labeled["date"] < asof_date)]

    if train_df.empty:
        raise RuntimeError(
            f"No labeled training rows in the {TRAIN_WINDOW_MONTHS}-month window "
            f"before {asof_date.date()} — is panel_dataset.parquet stale or too short?"
        )

    model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        is_unbalance=True, random_state=42, verbosity=-1
    )
    model.fit(train_df[FEATURE_COLS], train_df["is_top_decile"])
    return model, len(train_df), train_df["date"].nunique()


def pick_top_n(panel, asof_date, model):
    day_df = panel[panel["date"] == asof_date].copy()
    if day_df.empty:
        raise RuntimeError(f"No panel rows for {asof_date.date()} — check panel freshness.")

    liq_cutoff = day_df["avg_traded_value_20"].quantile(LIQUIDITY_PCT_FLOOR)
    vol_cutoff = day_df["realized_vol_20"].quantile(MAX_VOL_PCT)
    eligible = day_df[(day_df["avg_traded_value_20"] >= liq_cutoff) &
                       (day_df["realized_vol_20"] <= vol_cutoff)]
    if len(eligible) < PORTFOLIO_SIZE:
        eligible = day_df  # not enough passed the filter — fall back, same as the backtest

    eligible = eligible.assign(pred_prob=model.predict_proba(eligible[FEATURE_COLS])[:, 1])
    return eligible.sort_values("pred_prob", ascending=False).head(PORTFOLIO_SIZE)


# ==============================================================
# MAIN
# ==============================================================
def main():
    print("=" * 70)
    print("PAPER TRADER — Cross-Sectional Nifty 50 Ranker (simulation only)")
    print("No real orders are placed by this script.")
    print("=" * 70)

    if not os.path.exists(PANEL_FILE):
        print(f"🛑 {PANEL_FILE} not found. Run the Phase 1 pipeline first, then re-run this.")
        return

    panel = pd.read_parquet(PANEL_FILE)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["date", "ticker"]).reset_index(drop=True)
    asof_date = panel["date"].max()

    staleness_days = (pd.Timestamp.today().normalize() - asof_date).days
    print(f"\nPanel latest date: {asof_date.date()}  ({staleness_days} calendar days old)")
    if staleness_days > PANEL_STALENESS_WARNING_DAYS:
        print(f"⚠️  Panel looks stale (> {PANEL_STALENESS_WARNING_DAYS} days). "
              f"Rerun the Phase 1 pipeline before trusting today's signal.")

    holdings = load_holdings()
    trade_rows = []
    live_prices = {}

    # ---- mark existing holdings to market (every run, informational) ----
    if not holdings.empty:
        live_prices, failed = fetch_live_prices(holdings["ticker"].tolist())
        if failed:
            print(f"⚠️  Could not fetch live prices for: {failed} — "
                  f"marking those at last known entry price instead.")

        holdings = holdings.copy()
        holdings["live_price"] = holdings.apply(
            lambda r: live_prices.get(r["ticker"], r["entry_price"]), axis=1
        )
        holdings["unrealized_pnl"] = (holdings["live_price"] - holdings["entry_price"]) * holdings["qty"]
        position_value = (holdings["live_price"] * holdings["qty"]).sum()

        print(f"\nCurrent paper position value: ₹{position_value:,.0f}  "
              f"(unrealized P&L: ₹{holdings['unrealized_pnl'].sum():,.0f})")
        print(holdings[["ticker", "qty", "entry_price", "live_price", "unrealized_pnl"]]
              .to_string(index=False))

        index_level = fetch_index_level()
        append_equity_curve({
            "date": asof_date, "event": "mark",
            "position_value": round(position_value, 2),
            "unrealized_pnl": round(holdings["unrealized_pnl"].sum(), 2),
            "nifty_level": index_level
        })

    # ---- decide whether today is a rebalance day ----
    last_rebal = last_rebalance_date()
    trading_dates = sorted(panel["date"].unique())
    idx_map = {d: i for i, d in enumerate(trading_dates)}

    if last_rebal is None:
        due, reason = True, "no prior paper positions — opening the book"
    else:
        last_idx = idx_map.get(pd.Timestamp(last_rebal))
        cur_idx = idx_map.get(asof_date)
        if last_idx is None or cur_idx is None:
            due, reason = False, "could not align dates to the panel's trading calendar — skipping"
        elif last_rebal == asof_date:
            due, reason = False, "already rebalanced using this panel date"
        else:
            elapsed = cur_idx - last_idx
            due = elapsed >= REBALANCE_EVERY_N_DAYS
            reason = f"{elapsed} trading days since last rebalance (need {REBALANCE_EVERY_N_DAYS})"

    print(f"\nRebalance due? {due}  ({reason})")
    if not due:
        print("No action today. Re-run after the next panel refresh / next trading day.")
        return

    # ---- close old positions (full liquidation), compute realized P&L ----
    available_capital = STARTING_CAPITAL
    if not holdings.empty:
        cost_basis = (holdings["entry_price"] * holdings["qty"]).sum()
        sale_proceeds = (holdings["live_price"] * holdings["qty"]).sum()
        available_capital = sale_proceeds

        entry_nifty = holdings["entry_nifty_level"].iloc[0]
        exit_nifty = fetch_index_level()
        portfolio_return_pct = (sale_proceeds - cost_basis) / cost_basis * 100
        nifty_return_pct = ((exit_nifty - entry_nifty) / entry_nifty * 100
                             if entry_nifty and exit_nifty else float("nan"))
        excess_return_pct = portfolio_return_pct - nifty_return_pct

        for _, r in holdings.iterrows():
            trade_rows.append({
                "date": asof_date, "action": "SELL", "ticker": r["ticker"],
                "qty": r["qty"], "price": r["live_price"],
                "realized_pnl": round((r["live_price"] - r["entry_price"]) * r["qty"], 2)
            })

        print(f"\nClosed {len(holdings)} old positions.")
        print(f"Period return:  portfolio {portfolio_return_pct:+.2f}%  |  "
              f"Nifty 50 {nifty_return_pct:+.2f}%  |  excess {excess_return_pct:+.2f}%")

        append_equity_curve({
            "date": asof_date, "event": "close",
            "position_value": round(sale_proceeds, 2),
            "period_excess_return_pct": round(excess_return_pct, 3),
            "nifty_level": exit_nifty
        })

    # ---- train + rank + open new positions ----
    model, n_train_rows, n_train_dates = train_ranker(panel, asof_date)
    print(f"\nTrained on {n_train_rows} rows across {n_train_dates} dates "
          f"(rolling {TRAIN_WINDOW_MONTHS}-month window).")

    picks = pick_top_n(panel, asof_date, model)
    print(f"Signal std this rebalance: {picks['pred_prob'].std():.3f} "
          f"(diagnostic — backtest folds ran 0.13-0.19)")

    tickers = picks["ticker"].tolist()
    live_prices_new, failed_new = fetch_live_prices(tickers)
    if failed_new:
        print(f"⚠️  Could not get entry prices for {failed_new} — dropping them from this "
              f"rebalance rather than trading blind.")
        picks = picks[~picks["ticker"].isin(failed_new)]

    if picks.empty:
        print("🛑 No investable picks after price lookups failed. Staying in cash this period.")
        save_holdings(pd.DataFrame(columns=HOLDINGS_COLUMNS))
        append_trade_log(trade_rows)
        return

    index_level = fetch_index_level()
    capital_per_position = available_capital / PORTFOLIO_SIZE
    new_holdings_rows = []
    for _, p in picks.iterrows():
        price = live_prices_new[p["ticker"]]
        qty = int(capital_per_position // price)
        if qty <= 0:
            print(f"⚠️  Skipping {p['ticker']}: price ₹{price:.2f} exceeds this rebalance's "
                  f"per-position allocation of ₹{capital_per_position:,.0f}.")
            continue
        new_holdings_rows.append({
            "ticker": p["ticker"], "entry_date": asof_date, "entry_price": price,
            "qty": qty, "entry_nifty_level": index_level, "pred_prob": round(p["pred_prob"], 4)
        })
        trade_rows.append({
            "date": asof_date, "action": "BUY", "ticker": p["ticker"],
            "qty": qty, "price": price, "realized_pnl": 0.0
        })

    new_holdings = pd.DataFrame(new_holdings_rows)
    save_holdings(new_holdings)
    append_trade_log(trade_rows)

    print(f"\n📈 New paper positions ({len(new_holdings)}):")
    print(new_holdings.to_string(index=False))
    print(f"\n✅ Ledger updated: {HOLDINGS_FILE}, {TRADE_LOG_FILE}, {EQUITY_CURVE_FILE}")
    print("No real orders were placed — this is a simulation only.")


if __name__ == "__main__":
    main()

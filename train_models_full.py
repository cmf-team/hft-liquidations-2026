"""
train_models_full.py — retrain on the full dataset via daily chunks.

Instead of loading the pre-sampled features_{btc,eth}.parquet (≈500k train rows),
this script processes each calendar day independently:

  For each day in [TRAIN_START, TRAIN_END) and [TRAIN_END, VAL_END):
    1. Step-sample raw trades to MAX_PER_DAY (avoids per-day OOM)
    2. Load full BBO for [day_start-5s, day_end+310s] — warm-up + markout lookahead
    3. Load full liq for [day_start-120s, day_end]   — warm-up for 120s windows
    4. Compute all features via features.compute_features()
    5. Compute τ=300s markout PnL
    6. Append valid rows to accumulator

BTC → LightGBM Regressor  (keep top 50%  by predicted PnL)
ETH → LightGBM Classifier (keep bottom 65% by predicted P(toxic))

Overwrites model_btc.pkl and model_eth.pkl.

Usage: python train_models_full.py
"""

from __future__ import annotations

import gc
import pickle
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from pathlib import Path

from features import compute_features, ALL_FEATURES, BYBIT_SHIFT_US

DATA         = Path("data")
TRAIN_START  = 1_764_547_200_000_000   # 2025-12-01 00:00 UTC µs
TRAIN_END    = 1_769_817_600_000_000   # 2026-02-01 00:00 UTC µs
VAL_END      = 1_772_582_400_000_000   # 2026-03-01 00:00 UTC µs
DAY_US       = 86_400_000_000          # one calendar day in µs
TAU_US       = 300_000_000             # 300 s markout
MAX_W        = 100_000.0

MAX_PER_DAY  = 50_000   # step-sample each day to this many trades
BBO_WARMUP   = 5_000_000      # 5 s  — for MidPriceVelocity5s
BBO_AHEAD    = 310_000_000    # 310 s — covers τ=300s markout + tolerance
LIQ_WARMUP   = 120_000_000    # 120 s — covers liq_notional_120s window

FEAT_COLS = [
    "liq_notional_30s", "liq_notional_120s", "liq_side_imbalance_30s",
    "bybit_liq_notional_30s", "liq_event_count_30s",
    "bbo_spread_bps", "bbo_imbalance",
    "side_buy", "opposing_cascade",
]

PARAMS_REG = {
    "objective": "regression", "metric": "rmse",
    "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 500,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 1.0, "verbose": -1, "seed": 42,
}
PARAMS_CLS = {
    "objective": "binary", "metric": "binary_logloss",
    "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 500,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 1.0, "verbose": -1, "seed": 42,
}

# ── sampled-baseline scores for comparison ────────────────────────────────────
BASELINE = {
    "btc": {"model": "Regressor @50%",  "score": 0.5403},
    "eth": {"model": "Classifier @65%", "score": 1.0340},
}


# ══════════════════════════════════════════════════════════════════════════════
# Per-day data loader
# ══════════════════════════════════════════════════════════════════════════════

def _scan_range(path: Path, ts_min: int, ts_max: int,
                max_rows: int | None = None) -> pl.DataFrame:
    lf = (pl.scan_parquet(path)
          .filter((pl.col("timestamp") >= ts_min) &
                  (pl.col("timestamp") < ts_max)))
    if max_rows is not None:
        n = lf.select(pl.len()).collect().item()
        if n == 0:
            return lf.collect()
        if n > max_rows:
            lf = lf.gather_every(n // max_rows)
    return lf.collect(engine="streaming").sort("timestamp")


def process_day(base: str, day_start: int, day_end: int) -> pd.DataFrame | None:
    """
    Return a DataFrame of (features + pnl_300 + w_i + target) for one calendar day.
    Returns None if no valid trades found.
    """
    perp       = f"perp_{base}usdt"
    bybit_tick = f"{base}usdt"

    trades = _scan_range(DATA/"binance_trades"/f"{perp}.parquet",
                         day_start, day_end, max_rows=MAX_PER_DAY)
    if len(trades) == 0:
        return None

    bbo = _scan_range(DATA/"binance_booktickers"/f"{perp}.parquet",
                      day_start - BBO_WARMUP, day_end + BBO_AHEAD)
    if len(bbo) == 0:
        return None

    liq_bn = _scan_range(DATA/"binance_liquidations"/f"{perp}.parquet",
                          day_start - LIQ_WARMUP, day_end)
    liq_bb = _scan_range(DATA/"bybit_liquidations"/f"{bybit_tick}.parquet",
                          day_start - LIQ_WARMUP, day_end)
    # Apply Bybit +200ms shift
    if len(liq_bb) > 0:
        liq_bb = liq_bb.with_columns(
            (pl.col("timestamp") + BYBIT_SHIFT_US).alias("timestamp")
        ).sort("timestamp")

    # Compute all 12 features
    feats = compute_features(trades, bbo, liq_bn, liq_bb, ALL_FEATURES)

    # Markout pnl at τ=300s
    bbo_ts  = bbo["timestamp"].to_numpy()
    bbo_mid = ((bbo["bid_price"] + bbo["ask_price"]) / 2.0).to_numpy()
    ts      = trades["timestamp"].to_numpy()
    price   = trades["price"].to_numpy()
    s_i     = np.where(trades["side"].to_numpy() == "buy", 1.0, -1.0)

    pos_exit = np.searchsorted(bbo_ts, ts + TAU_US, side="right") - 1
    pos_exit = np.clip(pos_exit, 0, len(bbo_ts) - 1)
    lag_ok   = (bbo_ts[pos_exit] - ts) >= (TAU_US - 30_000_000)
    pnl_300  = -s_i * (bbo_mid[pos_exit] - price) / price * 1e4 + 0.5

    df = feats.to_pandas()
    df["pnl_300"] = pnl_300
    df["w_i"]     = np.minimum(price * trades["amount"].to_numpy(), MAX_W)
    df["lag_ok"]  = lag_ok
    df["target"]  = (pnl_300 < 0).astype(np.int8)

    # Engineered features
    df["side_buy"] = (df["side"] == "buy").astype(np.float64)
    df["opposing_cascade"] = np.where(
        df["side"] == "buy",
        df["liq_notional_30s"] * (1.0 - df["liq_side_imbalance_30s"]) / 2.0,
        df["liq_notional_30s"] * (1.0 + df["liq_side_imbalance_30s"]) / 2.0,
    )

    return df[df["lag_ok"]].reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# Main loop
# ══════════════════════════════════════════════════════════════════════════════

def collect_asset(base: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process all days for one asset; return (train_df, val_df)."""
    print(f"\n{'═'*60}")
    print(f"  {base.upper()}/USDT Perp — daily chunk collection")
    print(f"{'═'*60}")

    train_chunks, val_chunks = [], []

    # Calendar days
    days = list(range(TRAIN_START, VAL_END, DAY_US))
    for i, day_start in enumerate(days):
        day_end  = day_start + DAY_US
        is_train = day_end <= TRAIN_END
        split    = "train" if is_train else "val"

        chunk = process_day(base, day_start, day_end)
        if chunk is None or len(chunk) == 0:
            continue

        if is_train:
            train_chunks.append(chunk)
        else:
            val_chunks.append(chunk)

        if (i + 1) % 10 == 0 or i == len(days) - 1:
            n_tr = sum(len(c) for c in train_chunks)
            n_vl = sum(len(c) for c in val_chunks)
            print(f"  day {i+1:3d}/{len(days)}  {split}  "
                  f"chunk={len(chunk):,}  "
                  f"train_total={n_tr:,}  val_total={n_vl:,}")
        gc.collect()

    train_df = pd.concat(train_chunks, ignore_index=True)
    val_df   = pd.concat(val_chunks,   ignore_index=True)
    print(f"\n  Collected:  train={len(train_df):,}  val={len(val_df):,}")
    print(f"  Val baseline wPnL: "
          f"{np.average(val_df['pnl_300'], weights=val_df['w_i']):.4f} bps")
    return train_df, val_df


def train_and_save(base: str, train_df: pd.DataFrame, val_df: pd.DataFrame,
                   params: dict, keep_pct: float, keep_above: bool,
                   out_path: str) -> float:
    """Train model, compute threshold, save pkl, return val Score."""
    X_tr = train_df[FEAT_COLS].values
    y_tr = (train_df["pnl_300"].values if params["objective"] == "regression"
            else train_df["target"].values)
    w_tr = train_df["w_i"].values

    ds = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, feature_name=FEAT_COLS)
    model = lgb.train(params, ds, num_boost_round=300,
                      callbacks=[lgb.log_evaluation(100)])

    # Threshold from train predictions
    train_preds = model.predict(X_tr)
    threshold   = float(np.percentile(train_preds, keep_pct))

    # Val Score
    X_vl    = val_df[FEAT_COLS].values
    pnl_val = val_df["pnl_300"].values
    w_val   = val_df["w_i"].values
    baseline = np.average(pnl_val, weights=w_val)

    val_preds = model.predict(X_vl)
    keep      = (val_preds >= threshold) if keep_above else (val_preds <= threshold)
    wm_kept   = np.average(pnl_val[keep], weights=w_val[keep])
    score     = wm_kept - baseline
    keep_pct_actual = keep.mean() * 100

    print(f"  threshold={threshold:.6f}  keep={keep_pct_actual:.1f}%  "
          f"score={score:+.4f} bps")

    pkg = {"model": model, "threshold": threshold,
           "keep_above": keep_above, "feat_cols": FEAT_COLS}
    with open(out_path, "wb") as f:
        pickle.dump(pkg, f, protocol=4)
    print(f"  Saved: {out_path}")
    return score


# ══════════════════════════════════════════════════════════════════════════════
# BTC
# ══════════════════════════════════════════════════════════════════════════════
btc_train, btc_val = collect_asset("btc")
del btc_train, btc_val  # re-collect cleanly for training
gc.collect()

btc_train, btc_val = collect_asset("btc")

print(f"\n── BTC Regressor (keep top 50% by predicted PnL) ────────────────")
btc_score = train_and_save(
    "btc", btc_train, btc_val,
    PARAMS_REG, keep_pct=50, keep_above=True,
    out_path="model_btc.pkl",
)
del btc_train, btc_val
gc.collect()


# ══════════════════════════════════════════════════════════════════════════════
# ETH
# ══════════════════════════════════════════════════════════════════════════════
eth_train, eth_val = collect_asset("eth")

print(f"\n── ETH Classifier (keep bottom 65% by predicted P(toxic)) ──────────")
eth_score = train_and_save(
    "eth", eth_train, eth_val,
    PARAMS_CLS, keep_pct=65, keep_above=False,
    out_path="model_eth.pkl",
)
del eth_train, eth_val
gc.collect()


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{'═'*60}")
print(f"  {'Asset':<8}  {'Model':<25}  {'Sampled':>9}  {'Full':>9}  {'Delta':>9}")
print(f"  {'-'*8}  {'-'*25}  {'-'*9}  {'-'*9}  {'-'*9}")
for asset, score, bline in [("BTC", btc_score, BASELINE["btc"]),
                              ("ETH", eth_score, BASELINE["eth"])]:
    delta = score - bline["score"]
    print(f"  {asset:<8}  {bline['model']:<25}  "
          f"{bline['score']:>+9.4f}  {score:>+9.4f}  {delta:>+9.4f}")
print(f"{'═'*60}")
print("  Positive delta = full-dataset training improved val Score")

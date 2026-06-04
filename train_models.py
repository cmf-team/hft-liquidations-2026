"""
Train and persist LightGBM models for the liquidation toxic-flow filter.

Outputs
-------
model_btc.pkl  –  LightGBM Regressor (predict pnl_300)
                  threshold = 50th-pct of train predictions  (keep where pred >= thresh)
model_eth.pkl  –  LightGBM Classifier (predict P(pnl_300 < 0))
                  threshold = 65th-pct of train predictions  (keep where pred <= thresh)

Each pkl is a dict:
  {"model": lgb.Booster, "threshold": float, "keep_above": bool, "feat_cols": list[str]}
"""

from __future__ import annotations

import pickle
import numpy as np
import polars as pl
import lightgbm as lgb
from pathlib import Path

DATA          = Path("data")
TRAIN_START   = 1_764_547_200_000_000   # 2025-12-01 00:00 UTC µs
TRAIN_END     = 1_769_817_600_000_000   # 2026-02-01 00:00 UTC µs
VAL_END       = 1_772_582_400_000_000   # 2026-03-01 00:00 UTC µs
TAU_US        = 300_000_000             # 300 s in µs
MAX_W         = 100_000.0
MAX_BBO       = 600_000

FEAT_COLS = [
    "liq_notional_30s",
    "liq_notional_120s",
    "liq_side_imbalance_30s",
    "bybit_liq_notional_30s",
    "liq_event_count_30s",
    "bbo_spread_bps",
    "bbo_imbalance",
    "side_buy",
    "opposing_cascade",
]

PARAMS_REG = {
    "objective":         "regression",
    "metric":            "rmse",
    "learning_rate":     0.02,
    "num_leaves":        15,
    "min_child_samples": 500,
    "feature_fraction":  0.8,
    "bagging_fraction":  0.8,
    "bagging_freq":      5,
    "lambda_l1":         0.1,
    "lambda_l2":         1.0,
    "verbose":           -1,
    "seed":              42,
}

PARAMS_CLS = {
    "objective":         "binary",
    "metric":            "binary_logloss",
    "learning_rate":     0.02,
    "num_leaves":        15,
    "min_child_samples": 500,
    "feature_fraction":  0.8,
    "bagging_fraction":  0.8,
    "bagging_freq":      5,
    "lambda_l1":         0.1,
    "lambda_l2":         1.0,
    "verbose":           -1,
    "seed":              42,
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_bbo(perp: str) -> tuple[np.ndarray, np.ndarray]:
    """Step-sample BBO for markout, return (timestamps, mid_prices)."""
    print(f"  Loading BBO for {perp} …")
    lf = (
        pl.scan_parquet(DATA / "binance_booktickers" / f"{perp}.parquet")
        .filter(
            (pl.col("timestamp") >= TRAIN_START) &
            (pl.col("timestamp") < VAL_END + TAU_US + 60_000_000)
        )
    )
    n = lf.select(pl.len()).collect().item()
    if n > MAX_BBO:
        lf = lf.gather_every(n // MAX_BBO)
    bbo = lf.collect(engine="streaming").sort("timestamp")
    bbo_ts  = bbo["timestamp"].to_numpy()
    bbo_mid = ((bbo["bid_price"] + bbo["ask_price"]) / 2.0).to_numpy()
    print(f"    {len(bbo):,} rows (step={n // MAX_BBO})")
    return bbo_ts, bbo_mid


def _markout(ts: np.ndarray, price: np.ndarray, s_i: np.ndarray,
             bbo_ts: np.ndarray, bbo_mid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pnl_300 and lag_ok masks."""
    pos_exit = np.searchsorted(bbo_ts, ts + TAU_US, side="right") - 1
    pos_exit = np.clip(pos_exit, 0, len(bbo_ts) - 1)
    lag_ok   = (bbo_ts[pos_exit] - ts) >= (TAU_US - 30_000_000)
    pnl_300  = -s_i * (bbo_mid[pos_exit] - price) / price * 1e4 + 0.5
    return pnl_300, lag_ok


def _add_engineered(df):
    """Add side_buy and opposing_cascade columns (in-place on pandas DataFrame)."""
    import pandas as pd
    df["side_buy"]          = (df["side"] == "buy").astype(np.float64)
    df["opposing_cascade"]  = np.where(
        df["side"] == "buy",
        df["liq_notional_30s"] * (1.0 - df["liq_side_imbalance_30s"]) / 2.0,
        df["liq_notional_30s"] * (1.0 + df["liq_side_imbalance_30s"]) / 2.0,
    )
    return df


def _build_dataset(base: str) -> tuple:
    """
    Load features_{base}.parquet, compute markout, return (X_train, y_train, w_train).
    """
    perp = f"perp_{base}usdt"
    bbo_ts, bbo_mid = _load_bbo(perp)

    print(f"  Loading features_{base}.parquet …")
    feats = pl.read_parquet(f"features_{base}.parquet").to_pandas()

    ts    = feats["timestamp"].to_numpy()
    price = feats["price"].to_numpy()
    s_i   = np.where(feats["side"].to_numpy() == "buy", 1.0, -1.0)
    w_i   = np.minimum(price * feats["amount"].to_numpy(), MAX_W)

    pnl_300, lag_ok = _markout(ts, price, s_i, bbo_ts, bbo_mid)
    feats["pnl_300"] = pnl_300
    feats["w_i"]     = w_i
    _add_engineered(feats)

    mask_tr = (
        (feats["timestamp"] >= TRAIN_START) &
        (feats["timestamp"] <  TRAIN_END) &
        lag_ok
    )
    train = feats[mask_tr].copy()
    print(f"    Train rows: {len(train):,}  "
          f"(lag_ok {lag_ok[:mask_tr.sum()].mean()*100:.1f}% valid)")
    return train


# ══════════════════════════════════════════════════════════════════════════════
# BTC — Regressor (keep top 50% by predicted PnL)
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Training BTC Regressor …")
train_btc = _build_dataset("btc")

X_tr = train_btc[FEAT_COLS].values
y_tr = train_btc["pnl_300"].values
w_tr = train_btc["w_i"].values

ds_btc = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, feature_name=FEAT_COLS)
model_btc = lgb.train(
    PARAMS_REG,
    ds_btc,
    num_boost_round=300,
    callbacks=[lgb.log_evaluation(100)],
)

# Threshold: 50th percentile of train predictions (keep where pred >= thresh)
train_preds_btc = model_btc.predict(X_tr)
thresh_btc      = float(np.percentile(train_preds_btc, 50))
print(f"  BTC threshold (p50 of train preds): {thresh_btc:.6f}")

pkg_btc = {
    "model":      model_btc,
    "threshold":  thresh_btc,
    "keep_above": True,    # keep if predicted_pnl >= threshold
    "feat_cols":  FEAT_COLS,
}
with open("model_btc.pkl", "wb") as f:
    pickle.dump(pkg_btc, f, protocol=4)
print("  Saved: model_btc.pkl")


# ══════════════════════════════════════════════════════════════════════════════
# ETH — Classifier (keep bottom 65% by predicted P(toxic))
# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("Training ETH Classifier …")
train_eth = _build_dataset("eth")

X_tr = train_eth[FEAT_COLS].values
y_tr = (train_eth["pnl_300"].values < 0).astype(np.int8)
w_tr = train_eth["w_i"].values

ds_eth = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, feature_name=FEAT_COLS)
model_eth = lgb.train(
    PARAMS_CLS,
    ds_eth,
    num_boost_round=300,
    callbacks=[lgb.log_evaluation(100)],
)

# Threshold: 65th percentile of train predictions (keep where pred <= thresh)
train_preds_eth = model_eth.predict(X_tr)
thresh_eth      = float(np.percentile(train_preds_eth, 65))
print(f"  ETH threshold (p65 of train preds): {thresh_eth:.6f}")

pkg_eth = {
    "model":      model_eth,
    "threshold":  thresh_eth,
    "keep_above": False,   # keep if predicted_prob_toxic <= threshold
    "feat_cols":  FEAT_COLS,
}
with open("model_eth.pkl", "wb") as f:
    pickle.dump(pkg_eth, f, protocol=4)
print("  Saved: model_eth.pkl")

print()
print("Done — models saved as model_btc.pkl and model_eth.pkl")

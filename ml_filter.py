"""
ML liquidation toxic-flow filter.

Usage:
    python ml_filter.py btc   # default
    python ml_filter.py eth

Two models:
  (A) LightGBM REGRESSOR: predict pnl_300 directly → keep trades with predicted_pnl > thresh
  (B) LightGBM CLASSIFIER: binary target pnl_300 < 0 → keep trades with predicted_prob < thresh

Features:
  - 7 original columns from features_{ticker}.parquet
  - side_buy        : 1 = taker buy, 0 = taker sell
  - opposing_cascade: sell-cascade notional for buys, buy-cascade notional for sells
      = liq_notional_30s * (1 ∓ liq_side_imbalance_30s) / 2
      This IS the rule-based filter signal; the ML model learns a refined threshold.

Target  : pnl_i(τ=300s) = -s_i * (mid_exit - price_entry)/price_entry * 1e4 + 0.5
Weights : w_i = min(price * amount, 100_000)
Train   : 2025-12-01 → 2026-01-31
Val     : 2026-02-01 → 2026-02-28
Score   : weighted_avg_PnL(kept) − weighted_avg_PnL(all)
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score

DATA  = Path("data")
PLOTS = Path("plots")
PLOTS.mkdir(exist_ok=True)

_arg   = sys.argv[1].lower() if len(sys.argv) > 1 else "btc"
BASE   = _arg.replace("usdt", "")          # "btc" or "eth"
PERP   = f"perp_{BASE}usdt"               # "perp_btcusdt" / "perp_ethusdt"
LABEL  = BASE.upper() + "/USDT Perp"

TRAIN_START_US = 1_764_547_200_000_000
TRAIN_END_US   = 1_769_817_600_000_000
VAL_END_US     = 1_772_582_400_000_000
TAU_US         = 300_000_000
MAX_W          = 100_000.0
RULE_BASELINE  = {"btc": 0.427, "eth": 0.427}.get(BASE, 0.427)   # same reference for both

FEAT_COLS = [
    # original 7
    "liq_notional_30s",
    "liq_notional_120s",
    "liq_side_imbalance_30s",
    "bybit_liq_notional_30s",
    "liq_event_count_30s",
    "bbo_spread_bps",
    "bbo_imbalance",
    # 5 new features
    "mid_price_velocity_5s",
    "trade_imbalance_60s",
    "relative_trade_size",
    "liq_velocity",
    "hour_of_day",
    # engineered
    "side_buy",           # trade direction
    "opposing_cascade",   # cascade opposing the trade direction (= rule-based signal)
]

FEAT_COLS_BASELINE = [
    "liq_notional_30s", "liq_notional_120s", "liq_side_imbalance_30s",
    "bybit_liq_notional_30s", "liq_event_count_30s", "bbo_spread_bps",
    "bbo_imbalance", "side_buy", "opposing_cascade",
]


# ══════════════════════════════════════════════════════════════════════════════
# 1. BBO for markout
# ══════════════════════════════════════════════════════════════════════════════
print(f"=== {LABEL} ===")
print("Loading BBO for markout (streaming)…")
bbo_lf = (
    pl.scan_parquet(DATA / "binance_booktickers" / f"{PERP}.parquet")
    .filter(
        (pl.col("timestamp") >= TRAIN_START_US) &
        (pl.col("timestamp") < VAL_END_US + TAU_US + 60_000_000)
    )
)
n_bbo = bbo_lf.select(pl.len()).collect().item()
MAX_BBO = 600_000
if n_bbo > MAX_BBO:
    step = n_bbo // MAX_BBO
    bbo_lf = bbo_lf.gather_every(step)
bbo = bbo_lf.collect(engine="streaming").sort("timestamp")
print(f"  BBO: {len(bbo):,} rows (step={n_bbo // MAX_BBO})")

bbo_ts  = bbo["timestamp"].to_numpy()
bbo_mid = ((bbo["bid_price"] + bbo["ask_price"]) / 2.0).to_numpy()


# ══════════════════════════════════════════════════════════════════════════════
# 2. Features + markout PnL
# ══════════════════════════════════════════════════════════════════════════════
print(f"Loading features_{BASE}.parquet…")
feats = pl.read_parquet(f"features_{BASE}.parquet").to_pandas()

ts    = feats["timestamp"].to_numpy()
price = feats["price"].to_numpy()
s_i   = np.where(feats["side"].to_numpy() == "buy", 1.0, -1.0)
w_i   = np.minimum(price * feats["amount"].to_numpy(), MAX_W)

pos_exit = np.searchsorted(bbo_ts, ts + TAU_US, side="right") - 1
pos_exit = np.clip(pos_exit, 0, len(bbo_ts) - 1)
lag_ok   = (bbo_ts[pos_exit] - ts) >= (TAU_US - 30_000_000)
pnl_300  = -s_i * (bbo_mid[pos_exit] - price) / price * 1e4 + 0.5

feats["pnl_300"]  = pnl_300
feats["w_i"]      = w_i
feats["lag_ok"]   = lag_ok
feats["side_buy"] = (feats["side"] == "buy").astype(np.float64)
feats["target"]   = (pnl_300 < 0).astype(np.int8)

# Opposing-cascade feature: cascade notional working against this trade
feats["opposing_cascade"] = np.where(
    feats["side"] == "buy",
    feats["liq_notional_30s"] * (1 - feats["liq_side_imbalance_30s"]) / 2,
    feats["liq_notional_30s"] * (1 + feats["liq_side_imbalance_30s"]) / 2,
)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Train / val split
# ══════════════════════════════════════════════════════════════════════════════
mask_tr = (feats["timestamp"] >= TRAIN_START_US) & (feats["timestamp"] < TRAIN_END_US) & feats["lag_ok"]
mask_vl = (feats["timestamp"] >= TRAIN_END_US)   & (feats["timestamp"] < VAL_END_US)   & feats["lag_ok"]

train = feats[mask_tr].copy()
val   = feats[mask_vl].copy()

pnl_val  = val["pnl_300"].values
w_val    = val["w_i"].values
baseline = np.average(pnl_val, weights=w_val)
val_days = (val["timestamp"].max() - val["timestamp"].min()) / 86_400_000_000

print(f"Train: {len(train):,}  Val: {len(val):,}  Val days: {val_days:.0f}")
print(f"Val baseline (all trades): {baseline:.4f} bps")

# Rule-based score for reference (computed consistently with same BBO)
rule_keep = val["opposing_cascade"] <= 200_000
rule_score = np.average(pnl_val[rule_keep], weights=w_val[rule_keep]) - baseline
print(f"Rule-based (θ=$200k) score with this BBO: {rule_score:+.4f} bps  "
      f"(reference: +{RULE_BASELINE:.3f} bps)")


# ══════════════════════════════════════════════════════════════════════════════
# 4. Training + sweep helpers
# ══════════════════════════════════════════════════════════════════════════════

def score_sweep(scores: np.ndarray, higher_is_keep: bool) -> pd.DataFrame:
    pcts = np.arange(0, 95, 5) if higher_is_keep else np.arange(5, 100, 5)
    rows = []
    for p in pcts:
        thresh = np.percentile(scores, p)
        keep   = (scores >= thresh) if higher_is_keep else (scores <= thresh)
        n_kept = int(keep.sum())
        if n_kept < 200:
            continue
        wm = np.average(pnl_val[keep], weights=w_val[keep])
        sc = wm - baseline
        tv = val.loc[keep, "w_i"].values.sum() * 2 / max(val_days, 1)
        rows.append({"keep_pct": keep.mean() * 100, "score": sc, "tv_day": tv})
    return pd.DataFrame(rows)


def best_score(results_df: pd.DataFrame) -> pd.Series:
    tv_ok = results_df["tv_day"] >= 500_000
    cand  = results_df[tv_ok] if tv_ok.any() else results_df
    return cand.sort_values("score").iloc[-1]


def train_and_sweep(feat_cols: list, label: str) -> dict:
    """Train Regressor + Classifier for feat_cols; return best scores."""
    Xtr = train[feat_cols].values
    Xvl = val[feat_cols].values
    ytr = train["pnl_300"].values
    wtr = train["w_i"].values

    print(f"\n── {label} ({len(feat_cols)} features) ─────────────────────────────")

    # Regressor
    ds_r = lgb.Dataset(Xtr, label=ytr, weight=wtr, feature_name=feat_cols)
    m_r  = lgb.train(
        {**params_reg, "feature_fraction": min(0.8, len(feat_cols) / len(feat_cols))},
        ds_r, num_boost_round=300,
        callbacks=[lgb.log_evaluation(300)],
    )
    pred_r = m_r.predict(Xvl)
    res_r  = score_sweep(pred_r, higher_is_keep=True)
    b_r    = best_score(res_r)

    # Classifier
    ytrc = train["target"].values
    ds_c = lgb.Dataset(Xtr, label=ytrc, weight=wtr, feature_name=feat_cols)
    m_c  = lgb.train(
        {**params_cls, "feature_fraction": min(0.8, len(feat_cols) / len(feat_cols))},
        ds_c, num_boost_round=300,
        callbacks=[lgb.log_evaluation(300)],
    )
    pred_c = m_c.predict(Xvl)
    auc    = roc_auc_score(val["target"].values, pred_c)
    res_c  = score_sweep(pred_c, higher_is_keep=False)
    b_c    = best_score(res_c)

    print(f"  Regressor  best: {b_r['score']:+.4f} bps @ {b_r['keep_pct']:.0f}% keep")
    print(f"  Classifier best: {b_c['score']:+.4f} bps @ {b_c['keep_pct']:.0f}% keep  (AUC {auc:.4f})")

    return {
        "label":      label,
        "reg_score":  b_r["score"], "reg_keep":  b_r["keep_pct"],
        "cls_score":  b_c["score"], "cls_keep":  b_c["keep_pct"],
        "auc":        auc,
        "model_reg":  m_r, "model_cls": m_c,
        "res_reg":    res_r, "res_cls":  res_c,
        "pred_reg":   pred_r, "pred_cls": pred_c,
        "feat_cols":  feat_cols,
    }


params_reg = {
    "objective": "regression", "metric": "rmse",
    "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 500,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 1.0, "verbose": -1, "seed": 42,
}
params_cls = {
    "objective": "binary", "metric": "binary_logloss",
    "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 500,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 1.0, "verbose": -1, "seed": 42,
}

# ── run baseline (9 features) and new (14 features) ──────────────────────────
res_base = train_and_sweep(FEAT_COLS_BASELINE, "Baseline 9-feature model")
res_new  = train_and_sweep(FEAT_COLS,          "Extended 14-feature model")

# ── comparison table ──────────────────────────────────────────────────────────
print(f"\n{'═'*72}")
print(f"  {'Model':<36}  {'Reg Score':>10}  {'keep%':>6}  {'Cls Score':>10}  {'keep%':>6}")
print(f"  {'-'*36}  {'-'*10}  {'-'*6}  {'-'*10}  {'-'*6}")
for r in [res_base, res_new]:
    print(f"  {r['label']:<36}  "
          f"{r['reg_score']:>+10.4f}  {r['reg_keep']:>5.0f}%  "
          f"{r['cls_score']:>+10.4f}  {r['cls_keep']:>5.0f}%")
print(f"{'═'*72}")
reg_delta = res_new["reg_score"] - res_base["reg_score"]
cls_delta = res_new["cls_score"] - res_base["cls_score"]
print(f"  Delta (14-feat − 9-feat):  Regressor {reg_delta:+.4f} bps  |  Classifier {cls_delta:+.4f} bps")
print(f"{'═'*72}")

# use the new model for feature importance and plots below
model_reg = res_new["model_reg"]
model_cls = res_new["model_cls"]
pred_reg  = res_new["pred_reg"]
pred_cls  = res_new["pred_cls"]
res_reg   = res_new["res_reg"]
res_cls   = res_new["res_cls"]
best_reg  = best_score(res_reg)
best_cls  = best_score(res_cls)

auc = roc_auc_score(val["target"].values, pred_cls)
print(f"\nExtended model — Val AUC: {auc:.4f}")


# ── feature importance ────────────────────────────────────────────────────────
fi_reg = pd.Series(model_reg.feature_importance("gain"), index=FEAT_COLS).sort_values(ascending=False)
fi_cls = pd.Series(model_cls.feature_importance("gain"), index=FEAT_COLS).sort_values(ascending=False)

print("\nFeature importances — Regressor (gain):")
for col, v in fi_reg.items():
    bar = "█" * int(v / max(fi_reg.max(), 1) * 20)
    print(f"  {col:<30}: {v:>12.1f}  {bar}")

print("\nFeature importances — Classifier (gain):")
for col, v in fi_cls.items():
    bar = "█" * int(v / max(fi_cls.max(), 1) * 20)
    print(f"  {col:<30}: {v:>12.1f}  {bar}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. Plots
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle(f"ML Filter — {LABEL}  (τ=300s)", fontsize=12)

# A: Feature importance — regressor
ax = axes[0, 0]
fi_reg.plot(kind="barh", ax=ax, color="steelblue", edgecolor="none")
ax.invert_yaxis()
ax.set_title("Regressor — Feature Importance (gain)")
ax.set_xlabel("Gain")

# B: Feature importance — classifier
ax = axes[0, 1]
fi_cls.plot(kind="barh", ax=ax, color="tomato", edgecolor="none")
ax.invert_yaxis()
ax.set_title("Classifier — Feature Importance (gain)")
ax.set_xlabel("Gain")

# C: Score vs keep% — regressor
ax = axes[1, 0]
if len(res_reg) > 0:
    ax.plot(res_reg["keep_pct"], res_reg["score"], marker="o", color="steelblue", lw=1.5)
ax.axhline(rule_score,     color="tomato",  ls="--", lw=1.5, label=f"Rule-based {rule_score:+.3f} bps")
ax.axhline(RULE_BASELINE,  color="orange",  ls="-.", lw=1.5, label=f"Reference +{RULE_BASELINE:.3f} bps")
ax.axhline(0, color="black", ls=":", lw=0.8)
ax.set_xlabel("Keep %")
ax.set_ylabel("Score (bps)")
ax.set_title("Regressor — Score vs Keep%")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# D: Score vs keep% — classifier
ax = axes[1, 1]
if len(res_cls) > 0:
    ax.plot(res_cls["keep_pct"], res_cls["score"], marker="o", color="tomato", lw=1.5)
ax.axhline(rule_score,     color="tomato",  ls="--", lw=1.5, label=f"Rule-based {rule_score:+.3f} bps")
ax.axhline(RULE_BASELINE,  color="orange",  ls="-.", lw=1.5, label=f"Reference +{RULE_BASELINE:.3f} bps")
ax.axhline(0, color="black", ls=":", lw=0.8)
ax.set_xlabel("Keep %")
ax.set_ylabel("Score (bps)")
ax.set_title("Classifier — Score vs Keep%")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(PLOTS / f"ml_filter_{BASE}.png", dpi=150, bbox_inches="tight")
plt.close("all")
print(f"\nSaved: plots/ml_filter_{BASE}.png")

model_reg.save_model(f"ml_model_reg_{BASE}.txt")
model_cls.save_model(f"ml_model_cls_{BASE}.txt")
print(f"Saved: ml_model_reg_{BASE}.txt  ml_model_cls_{BASE}.txt")

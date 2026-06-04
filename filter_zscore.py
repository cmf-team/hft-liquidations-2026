"""
Relative threshold filter — rolling z-score of 30s liq signal
Stats window: 4h clock time  |  W=30s fixed
z_thresh ∈ {1.0, 1.5, 2.0, 2.5, 3.0}
τ     ∈ {30, 120, 300}s
Baseline: absolute θ=$200k, W=30s (contra-cascade, same rule)

Filter rule:
  z_sell(t) = [sell_liq_30s(t) - μ_4h(sell)] / σ_4h(sell)
  z_buy(t)  = [buy_liq_30s(t)  - μ_4h(buy)]  / σ_4h(buy)
  f_i = 0  if  s_i=+1  AND  z_sell(t) > z_thresh
  f_i = 0  if  s_i=-1  AND  z_buy(t)  > z_thresh
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

DATA = Path("data")
OUT  = Path("plots")
OUT.mkdir(exist_ok=True)

TRAIN_START_US = 1_764_547_200_000_000
TRAIN_END_US   = 1_769_817_600_000_000
VAL_START_US   = 1_769_817_600_000_000
VAL_END_US     = 1_772_323_200_000_000

W_SEC          = 30
ROLL_H         = 4
MIN_PERIODS    = 100
TAUS           = [30, 120, 300]
Z_THRESHOLDS   = [1.0, 1.5, 2.0, 2.5, 3.0]
BASELINE_THETA = 200_000          # USD, absolute threshold
SAMPLE_N_TRAIN = 2_000_000
SAMPLE_N_VAL   =   500_000
TRAIN_DAYS     = 62
VAL_DAYS       = 28
MIN_TURNOVER   = 500_000          # USD/day

pd.set_option("display.float_format", "{:.4f}".format)


# ══════════════════════════════════════════════════════════════════════════════
# CORE UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def read_pq(path, ts_min, ts_max):
    tbl = pq.read_table(path, filters=[("timestamp",">=",ts_min),
                                        ("timestamp","<", ts_max)])
    df  = tbl.to_pandas()
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="us", utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def build_mid(bbo):
    ts  = bbo["timestamp"].values
    mid = (bbo["bid_price"].values + bbo["ask_price"].values) / 2.0
    idx = np.argsort(ts, kind="stable")
    return ts[idx], mid[idx]


def markout_pnl(ts, side, price, amount, mid_ts, mid_arr, tau_s):
    future = ts + np.timedelta64(tau_s, "s")
    pe = np.clip(np.searchsorted(mid_ts, ts,     side="right") - 1, 0, len(mid_arr)-1)
    px = np.clip(np.searchsorted(mid_ts, future, side="right") - 1, 0, len(mid_arr)-1)
    lag   = (mid_ts[px] - ts) / np.timedelta64(1, "s")
    valid = (lag >= tau_s - 1) & (lag <= tau_s + 5)
    s_i   = np.where(side == "buy", 1, -1)
    pnl   = -s_i * (mid_arr[px] - price) / price * 1e4 + 0.5
    w_i   = np.minimum(price * amount, 100_000)
    return pnl, w_i, valid, s_i


def roll_signal_30s(trade_ts, liq_ts, liq_not):
    """Sum of liq notional in [t-30s, t) for each trade (prefix-sum)."""
    order  = np.argsort(liq_ts, kind="stable")
    lts    = liq_ts[order]
    prefix = np.concatenate([[0.0], np.cumsum(liq_not[order])])
    W_dt   = np.timedelta64(W_SEC, "s")
    lo     = np.searchsorted(lts, trade_ts - W_dt, side="left")
    hi     = np.searchsorted(lts, trade_ts,         side="left")   # exclude liq at exact trade ts
    return prefix[hi] - prefix[lo]


def rolling_zscore(sig_vals, timestamps, roll_h=ROLL_H, min_periods=MIN_PERIODS):
    """
    Rolling z-score of sig_vals using a clock-time window of roll_h hours.
    NaN (warm-up / zero-std) → 0.0  (don't filter when history is thin).
    """
    s    = pd.Series(sig_vals.astype(np.float64),
                     index=pd.DatetimeIndex(timestamps))
    roll = s.rolling(f"{roll_h}h", min_periods=min_periods)
    mu   = roll.mean()
    std  = roll.std()
    z    = (s - mu) / std.where(std > 0)   # NaN when std=0
    return z.fillna(0.0).values


def score_filter(pnl, w_i, valid, f_i, not_, n_days):
    m        = valid
    all_w    = w_i[m].sum()
    kept     = f_i[m].astype(bool)
    kept_w   = w_i[m][kept].sum()
    if all_w == 0 or kept_w == 0:
        return dict(score=np.nan, pnl_all=np.nan, pnl_kept=np.nan,
                    filt_pct=np.nan, turnover=0.0, meets=False)
    pnl_all  = float(np.dot(pnl[m],       w_i[m])       / all_w)
    pnl_kept = float(np.dot(pnl[m][kept], w_i[m][kept]) / kept_w)
    filt_pct = float((1 - f_i[m].mean()) * 100)
    turnover = float(not_[m][kept].sum() / n_days)
    return dict(score=pnl_kept - pnl_all, pnl_all=pnl_all, pnl_kept=pnl_kept,
                filt_pct=filt_pct, turnover=turnover,
                meets=turnover >= MIN_TURNOVER)


# ══════════════════════════════════════════════════════════════════════════════
# LOAD + PRECOMPUTE
# ══════════════════════════════════════════════════════════════════════════════

def load_and_precompute(ts_min, ts_max, sample_n, label):
    print(f"\n{'='*65}")
    print(f"Loading {label} …")

    tr  = read_pq("data/binance_trades/perp_btcusdt.parquet",       ts_min, ts_max)
    bbo = read_pq("data/binance_booktickers/perp_btcusdt.parquet",  ts_min, ts_max)
    bnl = read_pq("data/binance_liquidations/perp_btcusdt.parquet", ts_min, ts_max)
    bbl = read_pq("data/bybit_liquidations/btcusdt.parquet",        ts_min, ts_max)
    bbl["timestamp"] += pd.Timedelta(milliseconds=200)
    for df in [bnl, bbl]:
        df["notional"] = df["price"] * df["amount"]
    liq = pd.concat([bnl, bbl], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    liq_sell = liq[liq["side"] == "sell"]
    liq_buy  = liq[liq["side"] == "buy"]

    mid_ts, mid_arr = build_mid(bbo)

    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(tr), min(sample_n, len(tr)), replace=False))
    s   = tr.iloc[idx].reset_index(drop=True)
    ts_s = s["timestamp"].values
    not_ = s["price"].values * s["amount"].values

    print(f"  trades={len(tr):,}  sample={len(s):,}")

    # 30s raw signals
    print("  Computing 30s liq signals …")
    sell_sig = roll_signal_30s(ts_s, liq_sell["timestamp"].values, liq_sell["notional"].values)
    buy_sig  = roll_signal_30s(ts_s, liq_buy["timestamp"].values,  liq_buy["notional"].values)

    # 4h rolling z-scores
    print(f"  Computing {ROLL_H}h rolling z-scores …")
    z_sell = rolling_zscore(sell_sig, ts_s)
    z_buy  = rolling_zscore(buy_sig,  ts_s)

    # markout PnL
    print("  Computing markout PnL …")
    tau_data = {}
    for tau in TAUS:
        pnl, w_i, valid, s_i = markout_pnl(
            ts_s, s["side"].values, s["price"].values, s["amount"].values,
            mid_ts, mid_arr, tau)
        tau_data[tau] = dict(pnl=pnl, w_i=w_i, valid=valid, s_i=s_i)
        wav = np.average(pnl[valid], weights=w_i[valid])
        print(f"    τ={tau:3d}s: valid={valid.sum():,}  wPnL_all={wav:.4f} bps")

    return dict(ts=ts_s, not_=not_, sell_sig=sell_sig, buy_sig=buy_sig,
                z_sell=z_sell, z_buy=z_buy, tau_data=tau_data)


pre_tr = load_and_precompute(TRAIN_START_US, TRAIN_END_US, SAMPLE_N_TRAIN, "TRAIN")
pre_vl = load_and_precompute(VAL_START_US,   VAL_END_US,   SAMPLE_N_VAL,   "VAL")


# ══════════════════════════════════════════════════════════════════════════════
# GRID SEARCH + BASELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_zscore_grid(pre, n_days):
    rows = []
    for z_thresh in Z_THRESHOLDS:
        f_z = np.ones(len(pre["ts"]), dtype=np.int8)
        f_z[(pre["tau_data"][TAUS[0]]["s_i"] == +1) & (pre["z_sell"] > z_thresh)] = 0
        f_z[(pre["tau_data"][TAUS[0]]["s_i"] == -1) & (pre["z_buy"]  > z_thresh)] = 0

        for tau in TAUS:
            td = pre["tau_data"][tau]
            # rebuild f_i per tau using s_i from that tau (should be same, but clean)
            f_i = np.ones(len(pre["ts"]), dtype=np.int8)
            f_i[(td["s_i"] == +1) & (pre["z_sell"] > z_thresh)] = 0
            f_i[(td["s_i"] == -1) & (pre["z_buy"]  > z_thresh)] = 0
            res = score_filter(td["pnl"], td["w_i"], td["valid"], f_i, pre["not_"], n_days)
            rows.append(dict(filter="zscore", z_thresh=z_thresh, tau=tau, **res))
    return pd.DataFrame(rows)


def run_baseline(pre, n_days):
    rows = []
    for tau in TAUS:
        td = pre["tau_data"][tau]
        f_i = np.ones(len(pre["ts"]), dtype=np.int8)
        f_i[(td["s_i"] == +1) & (pre["sell_sig"] > BASELINE_THETA)] = 0
        f_i[(td["s_i"] == -1) & (pre["buy_sig"]  > BASELINE_THETA)] = 0
        res = score_filter(td["pnl"], td["w_i"], td["valid"], f_i, pre["not_"], n_days)
        rows.append(dict(filter="baseline", z_thresh=np.nan, tau=tau, **res))
    return pd.DataFrame(rows)


print(f"\n{'='*65}")
print("Running grid search …")
df_tr = pd.concat([run_zscore_grid(pre_tr, TRAIN_DAYS),
                   run_baseline(pre_tr, TRAIN_DAYS)], ignore_index=True)
df_vl = pd.concat([run_zscore_grid(pre_vl, VAL_DAYS),
                   run_baseline(pre_vl, VAL_DAYS)],   ignore_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# REPORT
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*65}")
print("RESULTS  (W=30s, contra-cascade, meets turnover ✓)")
print(f"{'='*65}")

hdr = (f"{'z_thresh':>9}  {'τ':>5}  "
       f"{'score_tr':>9}  {'filt%_tr':>9}  {'turn_tr/d':>12}  "
       f"{'score_vl':>9}  {'filt%_vl':>9}  {'turn_vl/d':>12}  {'ok':>3}")
print(hdr)
print("-" * 90)

for tau in TAUS:
    tr_base = df_tr[(df_tr["filter"]=="baseline") & (df_tr["tau"]==tau)].iloc[0]
    vl_base = df_vl[(df_vl["filter"]=="baseline") & (df_vl["tau"]==tau)].iloc[0]
    ok = "✓" if (tr_base["meets"] and vl_base["meets"]) else "✗"
    print(f"{'baseline':>9}  {tau:5d}  "
          f"{tr_base['score']:9.4f}  {tr_base['filt_pct']:9.2f}%  ${tr_base['turnover']:>11,.0f}  "
          f"{vl_base['score']:9.4f}  {vl_base['filt_pct']:9.2f}%  ${vl_base['turnover']:>11,.0f}  {ok}")

    for z_thresh in Z_THRESHOLDS:
        tr_r = df_tr[(df_tr["filter"]=="zscore") & (df_tr["tau"]==tau) &
                     (df_tr["z_thresh"]==z_thresh)].iloc[0]
        vl_r = df_vl[(df_vl["filter"]=="zscore") & (df_vl["tau"]==tau) &
                     (df_vl["z_thresh"]==z_thresh)].iloc[0]
        ok = "✓" if (tr_r["meets"] and vl_r["meets"]) else "✗"
        # delta vs baseline
        d_tr = tr_r["score"] - tr_base["score"]
        d_vl = vl_r["score"] - vl_base["score"]
        print(f"{z_thresh:>9.1f}  {tau:5d}  "
              f"{tr_r['score']:9.4f}  {tr_r['filt_pct']:9.2f}%  ${tr_r['turnover']:>11,.0f}  "
              f"{vl_r['score']:9.4f}  {vl_r['filt_pct']:9.2f}%  ${vl_r['turnover']:>11,.0f}  {ok}"
              f"  Δ_tr={d_tr:+.4f}  Δ_vl={d_vl:+.4f}")
    print()

# summary: best z_thresh per τ on train (meets both constraints)
print(f"{'='*65}")
print("Best z_thresh per τ (max train score, both periods meet turnover):")
for tau in TAUS:
    tr_z = df_tr[(df_tr["filter"]=="zscore") & (df_tr["tau"]==tau) & df_tr["meets"]]
    if tr_z.empty:
        print(f"  τ={tau:3d}s: no valid z-score config"); continue
    # cross-check val meets constraint
    valid_zt = []
    for _, row in tr_z.iterrows():
        vl_r = df_vl[(df_vl["filter"]=="zscore") & (df_vl["tau"]==tau) &
                     (df_vl["z_thresh"]==row["z_thresh"])]
        if not vl_r.empty and vl_r.iloc[0]["meets"]:
            valid_zt.append(row)
    if not valid_zt:
        print(f"  τ={tau:3d}s: val turnover constraint not met"); continue
    best = max(valid_zt, key=lambda r: r["score"])
    zt   = best["z_thresh"]
    vl_r = df_vl[(df_vl["filter"]=="zscore") & (df_vl["tau"]==tau) &
                 (df_vl["z_thresh"]==zt)].iloc[0]
    bl_t = df_tr[(df_tr["filter"]=="baseline") & (df_tr["tau"]==tau)].iloc[0]
    bl_v = df_vl[(df_vl["filter"]=="baseline") & (df_vl["tau"]==tau)].iloc[0]
    print(f"  τ={tau:3d}s:  z*={zt:.1f}  "
          f"train score={best['score']:.4f} (Δ={best['score']-bl_t['score']:+.4f})  "
          f"val score={vl_r['score']:.4f} (Δ={vl_r['score']-bl_v['score']:+.4f})")


# ── z-score diagnostic stats ─────────────────────────────────────────────────
print(f"\n{'='*65}")
print("Z-score diagnostic (train sample):")
for name, z in [("z_sell", pre_tr["z_sell"]), ("z_buy", pre_tr["z_buy"])]:
    print(f"  {name}: mean={z.mean():.3f}  std={z.std():.3f}  "
          f"p50={np.percentile(z,50):.3f}  p95={np.percentile(z,95):.3f}  "
          f"p99={np.percentile(z,99):.3f}  max={z.max():.2f}")
    for zt in Z_THRESHOLDS:
        print(f"    z>{zt:.1f}: {(z>zt).mean()*100:.2f}% of trades")


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{'='*65}")
print("Saving plots …")

# ── Fig 1: Score vs z_thresh (train and val, 3 τ panels) ─────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
fig.suptitle("Z-score filter: Score vs threshold  (W=30s, 4h rolling stats)",
             fontsize=12, fontweight="bold")

colors = {"train": "steelblue", "val": "tomato"}
for col, tau in enumerate(TAUS):
    ax  = axes[col]
    bl_t = df_tr[(df_tr["filter"]=="baseline") & (df_tr["tau"]==tau)].iloc[0]["score"]
    bl_v = df_vl[(df_vl["filter"]=="baseline") & (df_vl["tau"]==tau)].iloc[0]["score"]

    tr_scores = [df_tr[(df_tr["filter"]=="zscore") &
                       (df_tr["tau"]==tau) &
                       (df_tr["z_thresh"]==zt)].iloc[0]["score"]
                 for zt in Z_THRESHOLDS]
    vl_scores = [df_vl[(df_vl["filter"]=="zscore") &
                       (df_vl["tau"]==tau) &
                       (df_vl["z_thresh"]==zt)].iloc[0]["score"]
                 for zt in Z_THRESHOLDS]
    filt_pcts = [df_tr[(df_tr["filter"]=="zscore") &
                       (df_tr["tau"]==tau) &
                       (df_tr["z_thresh"]==zt)].iloc[0]["filt_pct"]
                 for zt in Z_THRESHOLDS]

    ax.plot(Z_THRESHOLDS, tr_scores, "o-", color="steelblue", lw=2, label="train (z-score)")
    ax.plot(Z_THRESHOLDS, vl_scores, "s-", color="tomato",    lw=2, label="val (z-score)")
    ax.axhline(bl_t, color="steelblue", ls="--", lw=1.2, alpha=0.7, label=f"train baseline ({bl_t:.3f})")
    ax.axhline(bl_v, color="tomato",    ls="--", lw=1.2, alpha=0.7, label=f"val baseline ({bl_v:.3f})")
    ax.axhline(0,    color="black",     ls=":",  lw=0.8)

    # secondary axis: % filtered
    ax2 = ax.twinx()
    ax2.plot(Z_THRESHOLDS, filt_pcts, "^--", color="gray", lw=1, alpha=0.6)
    ax2.set_ylabel("% filtered (gray)", fontsize=8, color="gray")
    ax2.tick_params(axis="y", labelcolor="gray", labelsize=7)

    ax.set_title(f"τ = {tau}s", fontsize=11)
    ax.set_xlabel("z_thresh")
    ax.set_ylabel("Score (bps)")
    ax.set_xticks(Z_THRESHOLDS)
    ax.legend(fontsize=7, loc="best")

plt.tight_layout()
fig.savefig(OUT / "zscore_score_vs_thresh.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {OUT / 'zscore_score_vs_thresh.png'}")
plt.close()

# ── Fig 2: Z-score distributions (sell & buy, train) ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Z-score distributions — train sample (4h rolling, W=30s)", fontsize=12)
for ax, (name, z, color) in zip(axes, [
    ("z_sell  (blocks taker buys)", pre_tr["z_sell"], "steelblue"),
    ("z_buy   (blocks taker sells)", pre_tr["z_buy"],  "tomato"),
]):
    clip_z = np.clip(z, -3, 8)
    ax.hist(clip_z, bins=120, color=color, edgecolor="none", alpha=0.8, density=True)
    for zt, ls in zip([1.0, 1.5, 2.0, 2.5, 3.0], [":", "--", "-.", ":", "--"]):
        ax.axvline(zt, color="black", lw=1, ls=ls, alpha=0.7,
                   label=f"z={zt}  ({(z>zt).mean()*100:.1f}%)")
    ax.set_title(name)
    ax.set_xlabel("z-score (clipped −3 to 8)")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
plt.tight_layout()
fig.savefig(OUT / "zscore_distributions.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {OUT / 'zscore_distributions.png'}")
plt.close()

# ── Fig 3: Comparison bar chart — train vs val, all τ ────────────────────────
# Pick the best z_thresh on train for each τ
best_zt_per_tau = {}
for tau in TAUS:
    tr_z = df_tr[(df_tr["filter"]=="zscore") & (df_tr["tau"]==tau) & df_tr["meets"]]
    if not tr_z.empty:
        best_zt_per_tau[tau] = tr_z.loc[tr_z["score"].idxmax(), "z_thresh"]
    else:
        best_zt_per_tau[tau] = 2.0  # fallback

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Z-score filter vs Absolute baseline — best z* per τ  (W=30s)", fontsize=12)

for ax, (period, df_plot, n_days, label) in zip(axes, [
    ("Train", df_tr, TRAIN_DAYS, "Train"),
    ("Val",   df_vl, VAL_DAYS,   "Val"),
]):
    x      = np.arange(len(TAUS))
    w      = 0.35
    bl_sc  = [df_plot[(df_plot["filter"]=="baseline") &
                      (df_plot["tau"]==tau)].iloc[0]["score"] for tau in TAUS]
    zs_sc  = [df_plot[(df_plot["filter"]=="zscore") &
                      (df_plot["tau"]==tau) &
                      (df_plot["z_thresh"]==best_zt_per_tau[tau])].iloc[0]["score"]
              for tau in TAUS]
    bl_flt = [df_plot[(df_plot["filter"]=="baseline") &
                      (df_plot["tau"]==tau)].iloc[0]["filt_pct"] for tau in TAUS]
    zs_flt = [df_plot[(df_plot["filter"]=="zscore") &
                      (df_plot["tau"]==tau) &
                      (df_plot["z_thresh"]==best_zt_per_tau[tau])].iloc[0]["filt_pct"]
              for tau in TAUS]

    bars1 = ax.bar(x - w/2, bl_sc, w, label="Baseline (θ=$200k)",
                   color="steelblue", alpha=0.85)
    bars2 = ax.bar(x + w/2, zs_sc, w,
                   label=[f"Z-score (z*={best_zt_per_tau[t]:.1f})" for t in TAUS][0],
                   color="darkorange", alpha=0.85)
    ax.axhline(0, color="black", lw=1)

    # annotate filter %
    for bar, fp in zip(bars1, bl_flt):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                f"{fp:.1f}%", ha="center", va="bottom", fontsize=7, color="steelblue")
    for bar, fp in zip(bars2, zs_flt):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                f"{fp:.1f}%", ha="center", va="bottom", fontsize=7, color="darkorange")

    ax.set_xticks(x)
    ax.set_xticklabels([f"τ={t}s" for t in TAUS])
    ax.set_ylabel("Score (bps)")
    ax.set_title(f"{label} — score comparison (% above bars = filtered)")
    ax.legend(fontsize=8)

plt.tight_layout()
fig.savefig(OUT / "zscore_vs_baseline.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {OUT / 'zscore_vs_baseline.png'}")
plt.close()

# ── Fig 4: Time series z_sell in train — filter activation ───────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
fig.suptitle("Z-score signal over time — train (sell-side, 4h rolling)", fontsize=12)

ts_dt   = pd.to_datetime(pre_tr["ts"])
z_sell  = pre_tr["z_sell"]

# downsample to 20k points for plot clarity
step    = max(1, len(ts_dt) // 20_000)
ts_plt  = ts_dt[::step]
z_plt   = z_sell[::step]
sig_plt = pre_tr["sell_sig"][::step]

ax1.plot(ts_plt, sig_plt / 1e6, lw=0.4, color="steelblue", alpha=0.8)
ax1.set_ylabel("30s sell liq notional (M USD)")
ax1.set_title("Raw signal")

ax2.plot(ts_plt, z_plt, lw=0.4, color="steelblue", alpha=0.7)
for zt, color in zip([1.5, 2.0, 3.0], ["gold", "orange", "red"]):
    ax2.axhline(zt, color=color, lw=1.2, ls="--", label=f"z={zt}")
ax2.set_ylabel("z-score")
ax2.set_title("Z-score (4h rolling)")
ax2.legend(fontsize=8, loc="upper right")

import matplotlib.dates as mdates
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)

plt.tight_layout()
fig.savefig(OUT / "zscore_timeseries.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {OUT / 'zscore_timeseries.png'}")
plt.close()

print("\nDone.")

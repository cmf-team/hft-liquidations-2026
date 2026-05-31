"""
Asymmetric threshold filter — separate θ_sell / θ_buy
W = 30s fixed.  Grid: θ_sell × θ_buy ∈ {100k,200k,500k,1M}²
τ ∈ {30, 120, 300}s  |  Train: 2025-12-01→2026-01-31  Val: 2026-02-01→2026-02-28

Filter rule (contra-cascade):
  f_i = 0  if  s_i == +1 (taker buy)  AND sell_liq[t-W,t] > θ_sell
  f_i = 0  if  s_i == -1 (taker sell) AND buy_liq[t-W,t]  > θ_buy
"""

import warnings
warnings.filterwarnings("ignore")

import itertools
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from pathlib import Path

DATA = Path("data")
OUT  = Path("plots")
OUT.mkdir(exist_ok=True)

# ─── constants ───────────────────────────────────────────────────────────────
TRAIN_START_US = 1_764_547_200_000_000
TRAIN_END_US   = 1_769_817_600_000_000
VAL_START_US   = 1_769_817_600_000_000
VAL_END_US     = 1_772_323_200_000_000

W              = 30                            # seconds, fixed
TAUS           = [30, 120, 300]
THETA_SELL     = [100_000, 200_000, 500_000, 1_000_000]
THETA_BUY      = [100_000, 200_000, 500_000, 1_000_000]
SAMPLE_N_TRAIN = 2_000_000
SAMPLE_N_VAL   =   500_000
TRAIN_DAYS     = 62
VAL_DAYS       = 28
MIN_TURNOVER   = 500_000                       # USD/day

pd.set_option("display.float_format", "{:.4f}".format)
np.set_printoptions(precision=4, suppress=True)


# ══════════════════════════════════════════════════════════════════════════════
# CORE FUNCTIONS (self-contained)
# ══════════════════════════════════════════════════════════════════════════════

def read_pq(path, ts_min, ts_max):
    tbl = pq.read_table(path, filters=[("timestamp",">=",ts_min),
                                        ("timestamp","<", ts_max)])
    df  = tbl.to_pandas()
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="us", utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def build_mid(bbo):
    mid = (bbo["bid_price"].values + bbo["ask_price"].values) / 2.0
    ts  = bbo["timestamp"].values
    idx = np.argsort(ts, kind="stable")
    return ts[idx], mid[idx]


def markout_pnl(ts, side, price, amount, mid_ts, mid_arr, tau_s):
    """Returns pnl (bps), w_i, valid mask, s_i arrays — all same length."""
    future = ts + np.timedelta64(tau_s, "s")
    pe = np.clip(np.searchsorted(mid_ts, ts,     side="right") - 1, 0, len(mid_arr)-1)
    px = np.clip(np.searchsorted(mid_ts, future, side="right") - 1, 0, len(mid_arr)-1)
    lag   = (mid_ts[px] - ts) / np.timedelta64(1, "s")
    valid = (lag >= tau_s - 1) & (lag <= tau_s + 5)
    s_i   = np.where(side == "buy", 1, -1)
    pnl   = -s_i * (mid_arr[px] - price) / price * 1e4 + 0.5
    w_i   = np.minimum(price * amount, 100_000)
    return pnl, w_i, valid, s_i


def roll_signal(trade_ts, liq_ts, liq_not, window_s):
    """Sum of liq_not in [t-W, t) for each trade timestamp."""
    order  = np.argsort(liq_ts, kind="stable")
    lts    = liq_ts[order]
    prefix = np.concatenate([[0.0], np.cumsum(liq_not[order])])
    W_dt   = np.timedelta64(window_s, "s")
    lo     = np.searchsorted(lts, trade_ts - W_dt, side="left")
    hi     = np.searchsorted(lts, trade_ts,         side="left")   # exclude liq at exact trade ts
    return prefix[hi] - prefix[lo]


def score_and_turnover(pnl, w_i, valid, f_i, n_days):
    """Weighted-avg PnL of kept vs all; daily turnover of kept."""
    m      = valid
    all_w  = w_i[m].sum()
    kept   = f_i[m].astype(bool)
    kept_w = w_i[m][kept].sum()
    if all_w == 0 or kept_w == 0:
        return np.nan, np.nan, 0.0
    pnl_all  = np.dot(pnl[m], w_i[m]) / all_w
    pnl_kept = np.dot(pnl[m][kept], w_i[m][kept]) / kept_w
    # turnover is from full sample (not filtered by valid mask) for consistency
    not_full    = (w_i / np.minimum(w_i / np.where(w_i>0,1,1), 1))  # recover notional cap
    # simpler: use price*amount directly — passed in separately
    return float(pnl_kept - pnl_all), float(pnl_kept), float(pnl_all)


# ══════════════════════════════════════════════════════════════════════════════
# LOAD + SAMPLE
# ══════════════════════════════════════════════════════════════════════════════

def load_period(ts_min, ts_max, sample_n, seed=42):
    print(f"  Loading data …")
    tr  = read_pq("data/binance_trades/perp_btcusdt.parquet",       ts_min, ts_max)
    bbo = read_pq("data/binance_booktickers/perp_btcusdt.parquet",  ts_min, ts_max)
    bnl = read_pq("data/binance_liquidations/perp_btcusdt.parquet", ts_min, ts_max)
    bbl = read_pq("data/bybit_liquidations/btcusdt.parquet",        ts_min, ts_max)
    bbl["timestamp"] += pd.Timedelta(milliseconds=200)
    for df in [bnl, bbl]:
        df["notional"] = df["price"] * df["amount"]
    liq = (pd.concat([bnl, bbl], ignore_index=True)
             .sort_values("timestamp").reset_index(drop=True))

    mid_ts, mid_arr = build_mid(bbo)

    liq_sell = liq[liq["side"] == "sell"]
    liq_buy  = liq[liq["side"] == "buy"]

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(tr), min(sample_n, len(tr)), replace=False))
    s   = tr.iloc[idx].reset_index(drop=True)

    ts    = s["timestamp"].values
    side  = s["side"].values
    price = s["price"].values
    amt   = s["amount"].values
    not_  = price * amt

    print(f"  trades={len(tr):,}  sample={len(s):,}  "
          f"liq_sell={len(liq_sell):,}  liq_buy={len(liq_buy):,}")

    return dict(ts=ts, side=side, price=price, amt=amt, not_=not_,
                mid_ts=mid_ts, mid_arr=mid_arr,
                liq_sell_ts=liq_sell["timestamp"].values,
                liq_sell_not=liq_sell["notional"].values,
                liq_buy_ts=liq_buy["timestamp"].values,
                liq_buy_not=liq_buy["notional"].values)


def precompute(d):
    """Markout PnL and liq signals for all τ (returns dict)."""
    out = {}
    for tau in TAUS:
        pnl, w_i, valid, s_i = markout_pnl(
            d["ts"], d["side"], d["price"], d["amt"],
            d["mid_ts"], d["mid_arr"], tau)
        out[tau] = dict(pnl=pnl, w_i=w_i, valid=valid, s_i=s_i)

    out["sell_sig"] = roll_signal(d["ts"], d["liq_sell_ts"], d["liq_sell_not"], W)
    out["buy_sig"]  = roll_signal(d["ts"], d["liq_buy_ts"],  d["liq_buy_not"],  W)
    out["not_"]     = d["not_"]
    return out


def run_grid(pre, n_days):
    """Full asymmetric grid search. Returns DataFrame of results."""
    rows = []
    for ts, tb, tau in itertools.product(THETA_SELL, THETA_BUY, TAUS):
        s_i      = pre[tau]["s_i"]
        pnl      = pre[tau]["pnl"]
        w_i      = pre[tau]["w_i"]
        valid    = pre[tau]["valid"]
        sell_sig = pre["sell_sig"]
        buy_sig  = pre["buy_sig"]

        f_i = np.ones(len(s_i), dtype=np.int8)
        f_i[(s_i == +1) & (sell_sig > ts)] = 0   # block taker buys near sell cascade
        f_i[(s_i == -1) & (buy_sig  > tb)] = 0   # block taker sells near buy cascade

        m       = valid
        all_w   = w_i[m].sum()
        kept    = f_i[m].astype(bool)
        kept_w  = w_i[m][kept].sum()
        if all_w == 0 or kept_w == 0:
            continue

        pnl_all  = float(np.dot(pnl[m],       w_i[m])       / all_w)
        pnl_kept = float(np.dot(pnl[m][kept], w_i[m][kept]) / kept_w)
        sc       = pnl_kept - pnl_all

        filt_pct = (1 - f_i[m].mean()) * 100
        turnover = float(pre["not_"][m][kept].sum() / n_days)
        meets    = turnover >= MIN_TURNOVER

        rows.append(dict(theta_sell=ts, theta_buy=tb, tau=tau,
                         score=sc, pnl_kept=pnl_kept, pnl_all=pnl_all,
                         filt_pct=filt_pct, turnover=turnover, meets=meets))
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("TRAIN  2025-12-01 → 2026-01-31")
print("=" * 70)
d_train = load_period(TRAIN_START_US, TRAIN_END_US, SAMPLE_N_TRAIN)
pre_tr  = precompute(d_train)
df_tr   = run_grid(pre_tr, TRAIN_DAYS)

print("=" * 70)
print("VAL    2026-02-01 → 2026-02-28")
print("=" * 70)
d_val  = load_period(VAL_START_US, VAL_END_US, SAMPLE_N_VAL)
pre_vl = precompute(d_val)
df_vl  = run_grid(pre_vl, VAL_DAYS)


# ══════════════════════════════════════════════════════════════════════════════
# REPORT — text tables
# ══════════════════════════════════════════════════════════════════════════════

def fmt_theta(v):
    return f"${v/1e3:.0f}k"

print("\n" + "=" * 70)
print("SCORE TABLES  (W=30s, contra-cascade filter, meets turnover ✓)")
print("=" * 70)

for tau in TAUS:
    print(f"\n── τ = {tau}s ─────────────────────────────────────────────────────")
    tr_sub = df_tr[(df_tr["tau"]==tau) & df_tr["meets"]]
    vl_sub = df_vl[(df_vl["tau"]==tau) & df_vl["meets"]]

    # build pivot: rows=θ_sell, cols=θ_buy
    pivot_tr = tr_sub.pivot(index="theta_sell", columns="theta_buy", values="score")
    pivot_vl = vl_sub.pivot(index="theta_sell", columns="theta_buy", values="score")

    print(f"\n  TRAIN score (bps):")
    hdr = "  θ_sell \\ θ_buy  " + "  ".join(f"{fmt_theta(c):>8}" for c in THETA_BUY)
    print(hdr)
    for ts in THETA_SELL:
        row_vals = "  ".join(
            f"{pivot_tr.loc[ts, tb]:8.4f}" if ts in pivot_tr.index and tb in pivot_tr.columns
            else "       -"
            for tb in THETA_BUY
        )
        print(f"  {fmt_theta(ts):>10}      {row_vals}")

    print(f"\n  VAL score (bps):")
    print(hdr)
    for ts in THETA_SELL:
        row_vals = "  ".join(
            f"{pivot_vl.loc[ts, tb]:8.4f}" if ts in pivot_vl.index and tb in pivot_vl.columns
            else "       -"
            for tb in THETA_BUY
        )
        print(f"  {fmt_theta(ts):>10}      {row_vals}")

    # best per train (among those meeting constraint on val too)
    merged = tr_sub.merge(
        vl_sub[["theta_sell","theta_buy","score","pnl_kept","filt_pct","turnover"]],
        on=["theta_sell","theta_buy"], suffixes=("_tr","_vl"))
    merged = merged[merged["meets"]]   # train already filtered; val all meet constraint
    if merged.empty:
        print("  [no valid configs]")
        continue
    best = merged.loc[merged["score_tr"].idxmax()]
    print(f"\n  Best on train:")
    print(f"    θ_sell={fmt_theta(best['theta_sell'])}  θ_buy={fmt_theta(best['theta_buy'])}")
    print(f"    train: score={best['score_tr']:.4f}  PnL_kept={best['pnl_kept_tr']:.4f}"
          f"  filtered={best['filt_pct_tr']:.2f}%  turnover=${best['turnover_tr']:,.0f}/d")
    print(f"    val  : score={best['score_vl']:.4f}  PnL_kept={best['pnl_kept_vl']:.4f}"
          f"  filtered={best['filt_pct_vl']:.2f}%  turnover=${best['turnover_vl']:,.0f}/d")

# symmetric baseline comparison
print("\n" + "=" * 70)
print("DELTA vs symmetric baseline (θ_buy=θ_sell=200k, W=30s)")
print("=" * 70)
for tau in TAUS:
    sym_tr = df_tr[(df_tr["tau"]==tau) &
                   (df_tr["theta_sell"]==200_000) &
                   (df_tr["theta_buy"]==200_000)]
    sym_vl = df_vl[(df_vl["tau"]==tau) &
                   (df_vl["theta_sell"]==200_000) &
                   (df_vl["theta_buy"]==200_000)]
    if sym_tr.empty or sym_vl.empty:
        continue
    s_tr = sym_tr.iloc[0]["score"]
    s_vl = sym_vl.iloc[0]["score"]

    tr_sub = df_tr[(df_tr["tau"]==tau) & df_tr["meets"]]
    vl_sub = df_vl[(df_vl["tau"]==tau) & df_vl["meets"]]
    if tr_sub.empty:
        continue
    best_tr = tr_sub.loc[tr_sub["score"].idxmax()]
    # corresponding val row
    vl_match = vl_sub[(vl_sub["theta_sell"]==best_tr["theta_sell"]) &
                      (vl_sub["theta_buy"]  ==best_tr["theta_buy"])]
    best_vl_score = vl_match.iloc[0]["score"] if not vl_match.empty else np.nan

    print(f"  τ={tau:3d}s:  sym_train={s_tr:.4f}  best_asym_train={best_tr['score']:.4f}"
          f"  Δtrain={best_tr['score']-s_tr:+.4f} bps"
          f"  |  sym_val={s_vl:.4f}  best_asym_val={best_vl_score:.4f}"
          f"  Δval={best_vl_score-s_vl:+.4f} bps")


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS  — 3×2 heatmaps (train / val per τ)
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(3, 2, figsize=(14, 15))
fig.suptitle("Asymmetric filter — Score heatmaps (W=30s)\n"
             "rows=θ_sell  cols=θ_buy", fontsize=13, fontweight="bold")

tl = [fmt_theta(v) for v in THETA_SELL]
bl = [fmt_theta(v) for v in THETA_BUY]

for row, tau in enumerate(TAUS):
    for col, (df_plot, period) in enumerate([(df_tr, "Train"), (df_vl, "Val")]):
        ax     = axes[row, col]
        sub    = df_plot[df_plot["tau"]==tau]
        pivot  = sub.pivot(index="theta_sell", columns="theta_buy", values="score")
        # reindex to ensure consistent ordering
        pivot  = pivot.reindex(index=THETA_SELL, columns=THETA_BUY)

        vmax   = max(abs(pivot.values[~np.isnan(pivot.values)]).max(), 0.01)
        im     = ax.imshow(pivot.values, cmap="RdYlGn",
                           vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(THETA_BUY)));  ax.set_xticklabels(bl, fontsize=9)
        ax.set_yticks(range(len(THETA_SELL))); ax.set_yticklabels(tl, fontsize=9)
        ax.set_xlabel("θ_buy", fontsize=9)
        ax.set_ylabel("θ_sell", fontsize=9)
        ax.set_title(f"{period}  τ={tau}s  score (bps)", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # annotate cells
        for i in range(len(THETA_SELL)):
            for j in range(len(THETA_BUY)):
                v = pivot.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                            fontsize=7.5,
                            color="white" if abs(v) > vmax*0.6 else "black")

        # mark best (by train score)
        best_sub = df_tr[(df_tr["tau"]==tau) & df_tr["meets"]]
        if not best_sub.empty:
            b = best_sub.loc[best_sub["score"].idxmax()]
            bi = THETA_SELL.index(b["theta_sell"])
            bj = THETA_BUY.index(b["theta_buy"])
            ax.plot(bj, bi, "w*", ms=14, markeredgecolor="black", markeredgewidth=0.5)

plt.tight_layout()
fig.savefig(OUT / "filter_asym_heatmaps.png", dpi=150, bbox_inches="tight")
print(f"\nSaved: {OUT / 'filter_asym_heatmaps.png'}")
plt.close("all")

# ── side-by-side PnL distribution for most asymmetric best config (τ=30s) ──
tau = 30
tr30  = df_tr[(df_tr["tau"]==tau) & df_tr["meets"]]
best  = tr30.loc[tr30["score"].idxmax()]
ts_b  = int(best["theta_sell"])
tb_b  = int(best["theta_buy"])

pnl, w_i, valid, s_i = (pre_tr[tau]["pnl"], pre_tr[tau]["w_i"],
                         pre_tr[tau]["valid"], pre_tr[tau]["s_i"])
sell_sig = pre_tr["sell_sig"]
buy_sig  = pre_tr["buy_sig"]
f_i = np.ones(len(s_i), dtype=np.int8)
f_i[(s_i == +1) & (sell_sig > ts_b)] = 0
f_i[(s_i == -1) & (buy_sig  > tb_b)] = 0

m = valid
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 4))
fig2.suptitle(f"PnL distribution — best asym filter (τ={tau}s, "
              f"θ_sell={fmt_theta(ts_b)}, θ_buy={fmt_theta(tb_b)})", fontsize=11)
for ax, mask2, label, color in [
    (axes2[0], f_i[m].astype(bool),  "Kept (f_i=1)",     "steelblue"),
    (axes2[1], ~f_i[m].astype(bool), "Filtered (f_i=0)", "tomato"),
]:
    p_sub = pnl[m][mask2].clip(-15, 15)
    w_sub = w_i[m][mask2]
    if len(p_sub) == 0:
        ax.set_title(label + " [empty]"); continue
    wav = np.average(p_sub, weights=w_sub)
    ax.hist(p_sub, bins=100, color=color, edgecolor="none", alpha=0.8, density=True)
    ax.axvline(0,   color="black",  lw=1.5, ls="--")
    ax.axvline(wav, color="orange", lw=2,   label=f"w-avg={wav:.3f} bps")
    ax.set_title(f"{label}  n={len(p_sub):,}")
    ax.set_xlabel("bps"); ax.set_ylabel("density")
    ax.legend(fontsize=9)
plt.tight_layout()
fig2.savefig(OUT / "filter_asym_pnl_dist.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT / 'filter_asym_pnl_dist.png'}")
plt.close("all")

print("\nDone.")

"""
Binary filter f_i(τ) ∈ {0,1}  —  liquidation-based toxic flow filter
BTC/USDT perp, Binance trades

Hypothesis
----------
Liquidation cascades temporarily dislocate price. Informed traders ("smart
money") trade against the displaced price, catching the mean-reversion. These
trades are toxic to the market maker (maker sells at the bottom, price
recovers; maker buys at the top, price drops).

Filter rule (contra-cascade):
  f_i = 0 (block) when the taker direction opposes recent large liquidations:
    • taker BUY  + sell_liq[t-W, t] > θ   (buyer catching sell-cascade bounce)
    • taker SELL + buy_liq[t-W, t]  > θ   (seller catching buy-cascade drop)

Score(τ) = weighted_avg_PnL(kept) − weighted_avg_PnL(all)   ← maximise
Constraint: kept daily turnover ≥ 500 000 USD
"""

import warnings
warnings.filterwarnings("ignore")

import itertools
import sys
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

DATA = Path("data")
OUT  = Path("plots")
OUT.mkdir(exist_ok=True)

# ─── ticker ─────────────────────────────────────────────────────────────────
_arg   = sys.argv[1].lower() if len(sys.argv) > 1 else "btc"
BASE   = _arg.replace("usdt", "")          # "btc" or "eth"
PERP   = f"perp_{BASE}usdt"                # "perp_btcusdt" / "perp_ethusdt"
BYBIT  = f"{BASE}usdt"                     # "btcusdt" / "ethusdt"
LABEL  = BASE.upper() + "/USDT Perp"      # "BTC/USDT Perp"

# ─── periods ────────────────────────────────────────────────────────────────
TRAIN_START_US = 1_764_547_200_000_000   # 2025-12-01 00:00 UTC
TRAIN_END_US   = 1_769_817_600_000_000   # 2026-02-01 00:00 UTC
VAL_START_US   = 1_769_817_600_000_000   # 2026-02-01 00:00 UTC
VAL_END_US     = 1_772_323_200_000_000   # 2026-02-28 23:59 UTC

TAUS       = [30, 120, 300]              # markout horizons (seconds)
WINDOWS    = [30, 60, 120, 300]          # lookback windows (seconds)
THRESHOLDS = [50_000, 200_000, 500_000,
              1_000_000, 5_000_000]      # USD notional in window
SAMPLE_N   = 2_000_000                  # trades to use for grid search

MIN_DAILY_TURNOVER = 500_000            # USD constraint
TRAIN_DAYS         = 62                 # Dec + Jan

pd.set_option("display.float_format", "{:.4f}".format)


# ══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def read_pq(path, ts_min, ts_max):
    tbl = pq.read_table(path,
                        filters=[("timestamp",">=",ts_min),
                                 ("timestamp","<", ts_max)])
    df = tbl.to_pandas()
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="us", utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def read_pq_large(path, ts_min, ts_max, max_rows=None):
    """Memory-safe loader for large parquet files using polars streaming.

    Row count is read from parquet footer metadata (near-instant).
    gather_every(step) + streaming engine avoids materialising the full
    file — peak memory scales with one row-group, not total rows.
    Returns a pandas DataFrame sorted by timestamp, same schema as read_pq.
    """
    lf = (
        pl.scan_parquet(path)
        .filter((pl.col("timestamp") >= ts_min) & (pl.col("timestamp") < ts_max))
    )
    if max_rows is not None:
        n = lf.select(pl.len()).collect().item()
        if n > max_rows:
            step = n // max_rows
            lf = lf.gather_every(step)
    df = lf.collect(engine="streaming").sort("timestamp").to_pandas()
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="us", utc=True)
    return df.reset_index(drop=True)


def build_mid(bbo: pd.DataFrame):
    """Return (ts_array, mid_array) sorted by timestamp."""
    mid = bbo.copy()
    mid["mid"] = (mid["bid_price"] + mid["ask_price"]) / 2.0
    ts_arr  = mid["timestamp"].values          # datetime64[us]
    mid_arr = mid["mid"].values                # float64
    order   = np.argsort(ts_arr, kind="stable")
    return ts_arr[order], mid_arr[order]


def markout_pnl(trade_ts, trade_side, trade_price, trade_amount,
                mid_ts, mid_arr, tau_s):
    """Vectorised markout PnL in bps for all trades."""
    future_ts = trade_ts + np.timedelta64(tau_s, "s")
    pe = np.searchsorted(mid_ts, trade_ts,  side="right") - 1
    px = np.searchsorted(mid_ts, future_ts, side="right") - 1
    pe = np.clip(pe, 0, len(mid_arr)-1)
    px = np.clip(px, 0, len(mid_arr)-1)

    actual_lag = (mid_ts[px] - trade_ts) / np.timedelta64(1, "s")
    valid = (actual_lag >= tau_s - 1) & (actual_lag <= tau_s + 5)

    m_entry = mid_arr[pe]
    m_exit  = mid_arr[px]
    s_i     = np.where(trade_side == "buy", 1, -1)
    pnl     = -s_i * (m_exit - trade_price) / trade_price * 1e4 + 0.5
    w_i     = np.minimum(trade_price * trade_amount, 100_000)

    return pnl, w_i, valid, s_i


def rolling_liq_signal(trade_ts, liq_ts, liq_notional, window_s):
    """
    For each trade timestamp, compute sum of liq notional in [t-W, t).
    Uses prefix-sum + searchsorted → O((n+m) log m).
    """
    order   = np.argsort(liq_ts, kind="stable")
    lts     = liq_ts[order]
    lnot    = liq_notional[order]
    prefix  = np.concatenate([[0.0], np.cumsum(lnot)])

    W   = np.timedelta64(window_s, "s")
    lo  = np.searchsorted(lts, trade_ts - W, side="left")
    hi  = np.searchsorted(lts, trade_ts,     side="left")   # exclude liq at exact trade ts
    return prefix[hi] - prefix[lo]


def compute_score(pnl, w_i, f_i):
    """Score = weighted avg PnL(kept) - weighted avg PnL(all)."""
    all_w  = w_i.sum()
    kept   = f_i.astype(bool)
    kept_w = w_i[kept].sum()
    if kept_w == 0 or all_w == 0:
        return np.nan, np.nan
    pnl_all  = np.dot(pnl, w_i) / all_w
    pnl_kept = np.dot(pnl[kept], w_i[kept]) / kept_w
    return float(pnl_kept - pnl_all), float(pnl_kept)


def turnover_per_day(trade_price, trade_amount, f_i, n_days):
    """Average daily turnover of kept trades (USD)."""
    not_ = trade_price * trade_amount
    return not_[f_i.astype(bool)].sum() / n_days


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("Loading train data …")

trades  = read_pq_large(DATA / "binance_trades"       / f"{PERP}.parquet",  TRAIN_START_US, TRAIN_END_US, max_rows=SAMPLE_N)
bbo     = read_pq_large(DATA / "binance_booktickers" / f"{PERP}.parquet",  TRAIN_START_US, TRAIN_END_US, max_rows=200_000)
bn_liq  = read_pq(      DATA / "binance_liquidations" / f"{PERP}.parquet", TRAIN_START_US, TRAIN_END_US)
bb_liq  = read_pq(      DATA / "bybit_liquidations"   / f"{BYBIT}.parquet",TRAIN_START_US, TRAIN_END_US)
bb_liq["timestamp"] += pd.Timedelta(milliseconds=200)

for df in [bn_liq, bb_liq]:
    df["notional"] = df["price"] * df["amount"]
liq = pd.concat([bn_liq, bb_liq], ignore_index=True).sort_values("timestamp").reset_index(drop=True)

mid_ts, mid_arr = build_mid(bbo)

# Split liquidations by side (for signal)
liq_sell = liq[liq["side"] == "sell"]
liq_buy  = liq[liq["side"] == "buy"]
liq_sell_ts  = liq_sell["timestamp"].values
liq_sell_not = liq_sell["notional"].values
liq_buy_ts   = liq_buy["timestamp"].values
liq_buy_not  = liq_buy["notional"].values

print(f"  trades  : {len(trades):>10,}")
print(f"  bbo     : {len(bbo):>10,}")
print(f"  liq     : {len(liq):>10,}  (sell={len(liq_sell):,}  buy={len(liq_buy):,})")


# ══════════════════════════════════════════════════════════════════════════════
# 2. SAMPLE TRADES
# ══════════════════════════════════════════════════════════════════════════════
print(f"\nSampling {SAMPLE_N:,} trades for grid search …")
rng = np.random.default_rng(42)
idx = np.sort(rng.choice(len(trades), min(SAMPLE_N, len(trades)), replace=False))
s   = trades.iloc[idx].copy().reset_index(drop=True)

ts_s    = s["timestamp"].values
side_s  = s["side"].values
price_s = s["price"].values
amt_s   = s["amount"].values

print(f"  sample size: {len(s):,}  "
      f"buy={( side_s=='buy').sum():,}  sell={(side_s=='sell').sum():,}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. MARKOUT PnL (all τ at once)
# ══════════════════════════════════════════════════════════════════════════════
print("\nComputing markout PnL …")
tau_results = {}
for tau in TAUS:
    pnl, w_i, valid, s_i = markout_pnl(ts_s, side_s, price_s, amt_s,
                                        mid_ts, mid_arr, tau)
    tau_results[tau] = dict(pnl=pnl, w_i=w_i, valid=valid, s_i=s_i)
    wav = np.average(pnl[valid], weights=w_i[valid])
    print(f"  τ={tau:3d}s: valid={valid.sum():,}  "
          f"weighted avg PnL={wav:.4f} bps")


# ══════════════════════════════════════════════════════════════════════════════
# 4. PRE-COMPUTE LIQ SIGNALS (per window)
# ══════════════════════════════════════════════════════════════════════════════
print("\nPre-computing liquidation signals …")
sig = {}
for W in WINDOWS:
    sig[W] = {
        "sell": rolling_liq_signal(ts_s, liq_sell_ts, liq_sell_not, W),
        "buy":  rolling_liq_signal(ts_s, liq_buy_ts,  liq_buy_not,  W),
    }
    nz_sell = (sig[W]["sell"] > 0).mean()
    nz_buy  = (sig[W]["buy"]  > 0).mean()
    print(f"  W={W:3d}s: sell_liq > 0 in {nz_sell*100:.1f}% | "
          f"buy_liq > 0 in {nz_buy*100:.1f}% of trades")


# ══════════════════════════════════════════════════════════════════════════════
# 5. GRID SEARCH
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("Grid search  (W × θ × τ)  …")
print(f"{'W':>5} {'θ (USD)':>12} {'τ':>5} "
      f"{'score':>8} {'PnL_kept':>10} {'filt%':>7} {'turnover/d':>12} {'ok':>4}")
print("-" * 65)

results = []
for W, theta, tau in itertools.product(WINDOWS, THRESHOLDS, TAUS):
    sell_sig = sig[W]["sell"]
    buy_sig  = sig[W]["buy"]
    s_i      = tau_results[tau]["s_i"]
    pnl      = tau_results[tau]["pnl"]
    w_i      = tau_results[tau]["w_i"]
    valid    = tau_results[tau]["valid"]

    # filter mask: 0 = block (toxic), 1 = keep
    f_i = np.ones(len(s), dtype=np.int8)
    # taker buy near sell cascade → block
    f_i[(s_i == +1) & (sell_sig > theta)] = 0
    # taker sell near buy cascade → block
    f_i[(s_i == -1) & (buy_sig  > theta)] = 0

    # only evaluate on valid markouts
    mask = valid
    score, pnl_kept = compute_score(pnl[mask], w_i[mask], f_i[mask])
    turnover = turnover_per_day(price_s[mask], amt_s[mask], f_i[mask], TRAIN_DAYS)
    filt_pct = (1 - f_i[mask].mean()) * 100
    meets    = turnover >= MIN_DAILY_TURNOVER

    results.append(dict(W=W, theta=theta, tau=tau, score=score,
                        pnl_kept=pnl_kept, filt_pct=filt_pct,
                        turnover=turnover, meets=meets))

    if meets:
        print(f"{W:5d} {theta:>12,.0f} {tau:5d} "
              f"{score:8.4f} {pnl_kept:10.4f} {filt_pct:7.2f}% "
              f"${turnover:>11,.0f}  ✓")

df_res = pd.DataFrame(results)

# Best configuration per τ (meets constraint, max score)
print("\n" + "=" * 65)
print("Best config per τ (max score, meets turnover constraint):")
best_rows = []
for tau in TAUS:
    sub = df_res[(df_res["tau"]==tau) & df_res["meets"]]
    if sub.empty:
        print(f"  τ={tau:3d}s: no valid configuration!")
        continue
    best = sub.loc[sub["score"].idxmax()]
    best_rows.append(best)
    print(f"  τ={tau:3d}s: W={best['W']:.0f}s  θ=${best['theta']:,.0f}  "
          f"score={best['score']:.4f} bps  PnL_kept={best['pnl_kept']:.4f} bps  "
          f"filtered={best['filt_pct']:.2f}%  "
          f"turnover=${best['turnover']:,.0f}/day")


# ══════════════════════════════════════════════════════════════════════════════
# 6. PICK BEST OVERALL CONFIG (τ=30s primary)
# ══════════════════════════════════════════════════════════════════════════════
primary_tau = 30
sub30 = df_res[(df_res["tau"]==primary_tau) & df_res["meets"]]
best_cfg = sub30.loc[sub30["score"].idxmax()]
BEST_W     = int(best_cfg["W"])
BEST_THETA = float(best_cfg["theta"])

print(f"\nBest config (τ={primary_tau}s): W={BEST_W}s  θ=${BEST_THETA:,.0f}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. VALIDATION (Feb 2026)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("Validation period (2026-02-01 → 2026-02-28) …")

vt      = read_pq_large(DATA / "binance_trades"       / f"{PERP}.parquet",  VAL_START_US, VAL_END_US, max_rows=500_000)
vbb     = read_pq_large(DATA / "binance_booktickers" / f"{PERP}.parquet",  VAL_START_US, VAL_END_US, max_rows=200_000)
vbn     = read_pq(      DATA / "binance_liquidations" / f"{PERP}.parquet", VAL_START_US, VAL_END_US)
vbb_liq = read_pq(      DATA / "bybit_liquidations"   / f"{BYBIT}.parquet",VAL_START_US, VAL_END_US)
vbb_liq["timestamp"] += pd.Timedelta(milliseconds=200)

for df in [vbn, vbb_liq]:
    df["notional"] = df["price"] * df["amount"]
vliq = pd.concat([vbn, vbb_liq], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
vliq_sell = vliq[vliq["side"]=="sell"]
vliq_buy  = vliq[vliq["side"]=="buy"]

vmid_ts, vmid_arr = build_mid(vbb)

# sample validation trades
vidx = np.sort(rng.choice(len(vt), min(500_000, len(vt)), replace=False))
vs   = vt.iloc[vidx].copy().reset_index(drop=True)
vts_s    = vs["timestamp"].values
vside_s  = vs["side"].values
vprice_s = vs["price"].values
vamt_s   = vs["amount"].values
VAL_DAYS = 28

print(f"  val trades sample: {len(vs):,}")

val_results = {}
for tau in TAUS:
    vpnl, vw, vvalid, vs_i = markout_pnl(
        vts_s, vside_s, vprice_s, vamt_s, vmid_ts, vmid_arr, tau)

    vsell_sig = rolling_liq_signal(
        vts_s, vliq_sell["timestamp"].values, vliq_sell["notional"].values, BEST_W)
    vbuy_sig  = rolling_liq_signal(
        vts_s, vliq_buy["timestamp"].values,  vliq_buy["notional"].values,  BEST_W)

    vf_i = np.ones(len(vs), dtype=np.int8)
    vf_i[(vs_i == +1) & (vsell_sig > BEST_THETA)] = 0
    vf_i[(vs_i == -1) & (vbuy_sig  > BEST_THETA)] = 0

    mask = vvalid
    vscore, vpnl_kept = compute_score(vpnl[mask], vw[mask], vf_i[mask])
    vturnover = turnover_per_day(vprice_s[mask], vamt_s[mask], vf_i[mask], VAL_DAYS)
    vpnl_all  = np.average(vpnl[mask], weights=vw[mask])
    vfilt_pct = (1 - vf_i[mask].mean()) * 100

    val_results[tau] = dict(score=vscore, pnl_all=vpnl_all,
                            pnl_kept=vpnl_kept, filt_pct=vfilt_pct,
                            turnover=vturnover, meets=vturnover>=MIN_DAILY_TURNOVER)
    ok = "✓" if vturnover >= MIN_DAILY_TURNOVER else "✗"
    print(f"  τ={tau:3d}s: score={vscore:.4f} bps  "
          f"PnL_all={vpnl_all:.4f}  PnL_kept={vpnl_kept:.4f}  "
          f"filtered={vfilt_pct:.2f}%  turnover=${vturnover:,.0f}/d {ok}")


# ══════════════════════════════════════════════════════════════════════════════
# 8. PLOTS
# ══════════════════════════════════════════════════════════════════════════════
print("\nSaving plots …")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle(f"Filter Grid Search — {LABEL}  "
             f"(best: W={BEST_W}s, θ=${BEST_THETA/1e3:.0f}k)",
             fontsize=13, fontweight="bold")

# ── score heatmaps per τ ─────────────────────────────────────────────────────
for col, tau in enumerate(TAUS):
    ax = axes[0, col]
    pivot = df_res[df_res["tau"] == tau].pivot(
        index="W", columns="theta", values="score")
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn",
                   vmin=-0.3, vmax=0.3)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"${v/1e3:.0f}k" for v in pivot.columns],
                       rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{w}s" for w in pivot.index], fontsize=8)
    ax.set_title(f"Score(τ={tau}s) — bps", fontsize=10)
    ax.set_xlabel("θ"); ax.set_ylabel("W")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    # mark best
    best_sub = df_res[(df_res["tau"]==tau) & df_res["meets"]]
    if not best_sub.empty:
        b = best_sub.loc[best_sub["score"].idxmax()]
        row = list(pivot.index).index(b["W"])
        col_ = list(pivot.columns).index(b["theta"])
        ax.plot(col_, row, "w*", ms=12)

# ── filter rate vs turnover ───────────────────────────────────────────────────
ax = axes[1, 0]
for tau in TAUS:
    sub = df_res[df_res["tau"]==tau].sort_values("filt_pct")
    ax.scatter(sub["filt_pct"], sub["turnover"]/1e6,
               label=f"τ={tau}s", alpha=0.6, s=20)
ax.axhline(MIN_DAILY_TURNOVER/1e6, color="red", ls="--", lw=1.5, label="min turnover")
ax.set_xlabel("% filtered"); ax.set_ylabel("daily turnover (M USD)")
ax.set_title("Filter rate vs kept turnover")
ax.legend(fontsize=8)
ax.set_yscale("log")

# ── score vs filter rate (τ=30s) ─────────────────────────────────────────────
ax = axes[1, 1]
sub = df_res[df_res["tau"]==30].sort_values("filt_pct")
ok  = sub["meets"]
ax.scatter(sub.loc[ok, "filt_pct"],  sub.loc[ok, "score"],
           color="steelblue", alpha=0.8, s=40, label="meets constraint")
ax.scatter(sub.loc[~ok,"filt_pct"], sub.loc[~ok,"score"],
           color="lightgray",  alpha=0.5, s=20, label="violates constraint")
ax.axhline(0, color="red", lw=1, ls="--")
ax.set_xlabel("% filtered"); ax.set_ylabel("score (bps)")
ax.set_title("Score vs filter rate (τ=30s)")
ax.legend(fontsize=8)

# ── train vs val score bar ────────────────────────────────────────────────────
ax = axes[1, 2]
train_scores = [df_res[(df_res["tau"]==t)&df_res["meets"]]["score"].max()
                for t in TAUS]
val_scores   = [val_results[t]["score"] for t in TAUS]
x = np.arange(len(TAUS))
w = 0.35
ax.bar(x - w/2, train_scores, w, label="train", color="steelblue", alpha=0.8)
ax.bar(x + w/2, val_scores,   w, label="val",   color="tomato",    alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels([f"τ={t}s" for t in TAUS])
ax.axhline(0, color="black", lw=1)
ax.set_ylabel("score (bps)"); ax.set_title("Train vs Val score")
ax.legend(fontsize=9)

plt.tight_layout()
fig.savefig(OUT / f"filter_grid_{BASE}.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {OUT / f'filter_grid_{BASE}.png'}")
plt.close("all")

# ── detailed: PnL distributions kept vs filtered (best config, τ=30s) ────────
tau = 30
pnl30, w30, valid30, si30 = markout_pnl(
    ts_s, side_s, price_s, amt_s, mid_ts, mid_arr, tau)
sell30 = sig[BEST_W]["sell"]
buy30  = sig[BEST_W]["buy"]
fi30 = np.ones(len(s), dtype=np.int8)
fi30[(si30 == +1) & (sell30 > BEST_THETA)] = 0
fi30[(si30 == -1) & (buy30  > BEST_THETA)] = 0

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
fig2.suptitle(f"PnL distributions — {LABEL}  best filter (W={BEST_W}s, θ=${BEST_THETA/1e3:.0f}k, τ=30s)",
              fontsize=12)

mask = valid30
for ax, title, mask2 in [
    (axes2[0], "Kept trades (f_i=1)",    fi30[mask].astype(bool)),
    (axes2[1], "Filtered trades (f_i=0)", ~fi30[mask].astype(bool)),
]:
    pnl_sub = pnl30[mask][mask2].clip(-15, 15)
    w_sub   = w30[mask][mask2]
    if len(pnl_sub) == 0:
        ax.set_title(title + " [empty]")
        continue
    wav2 = np.average(pnl_sub, weights=w_sub)
    ax.hist(pnl_sub, bins=100, color="steelblue" if "Kept" in title else "tomato",
            edgecolor="none", alpha=0.8, density=True)
    ax.axvline(0,    color="black", lw=1.5, ls="--")
    ax.axvline(wav2, color="orange", lw=2, label=f"w-avg={wav2:.2f} bps")
    ax.set_title(f"{title}  n={len(pnl_sub):,}")
    ax.set_xlabel("bps"); ax.set_ylabel("density"); ax.legend(fontsize=9)

plt.tight_layout()
fig2.savefig(OUT / f"filter_pnl_dist_{BASE}.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {OUT / f'filter_pnl_dist_{BASE}.png'}")
plt.close("all")

print("\nDone.")

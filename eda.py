"""
EDA: Liquidation-based toxic flow filter
Train: 2025-12-01 → 2026-01-31  |  Val: 2026-02-28
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

DATA = Path("data")
OUT  = Path("plots")
OUT.mkdir(exist_ok=True)

TICKER     = "perp:btcusdt"
TAU        = 30                       # seconds
TRAIN_START_US = 1_764_547_200_000_000   # 2025-12-01 00:00 UTC in µs
TRAIN_END_US   = 1_769_817_600_000_000   # 2026-02-01 00:00 UTC in µs

pd.set_option("display.float_format", "{:.4f}".format)

# ── helpers ──────────────────────────────────────────────────────────────────

def us_to_dt(series):
    return pd.to_datetime(series, unit="us", utc=True)

def read_parquet_filter(path, ts_min, ts_max):
    """Read parquet with pyarrow row-group filter on timestamp."""
    import pyarrow.compute as pc
    table = pq.read_table(
        path,
        filters=[("timestamp", ">=", ts_min), ("timestamp", "<", ts_max)],
    )
    df = table.to_pandas()
    df["timestamp"] = us_to_dt(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)

def load_btc(folder, ts_min, ts_max, bybit=False):
    f = list(DATA.glob(f"{folder}/*btc*.parquet"))[0]
    df = read_parquet_filter(f, ts_min, ts_max)
    if bybit:
        df["timestamp"] = df["timestamp"] + pd.Timedelta(milliseconds=200)
        df["source"] = "bybit"
    else:
        df["source"] = folder.split("_")[0]  # "binance" or "bybit"
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD (train only)
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Loading train data (2025-12-01 → 2026-01-31) …")

trades = load_btc("binance_trades",      TRAIN_START_US, TRAIN_END_US)
bbo    = load_btc("binance_booktickers", TRAIN_START_US, TRAIN_END_US)
bn_liq = load_btc("binance_liquidations",TRAIN_START_US, TRAIN_END_US)
bb_liq = load_btc("bybit_liquidations",  TRAIN_START_US, TRAIN_END_US, bybit=True)
bn_liq["source"] = "binance"

liq = pd.concat([bn_liq, bb_liq], ignore_index=True).sort_values("timestamp").reset_index(drop=True)

print(f"  trades  : {len(trades):>10,} rows")
print(f"  bbo     : {len(bbo):>10,} rows")
print(f"  bn_liq  : {len(bn_liq):>10,} rows")
print(f"  bb_liq  : {len(bb_liq):>10,} rows")


# ══════════════════════════════════════════════════════════════════════════════
# 2. NaN / GAP / ANOMALY CHECK
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("NaN check")

for name, df in [("trades", trades), ("bbo", bbo), ("liq", liq)]:
    nans = df.isnull().sum()
    total = nans.sum()
    print(f"  {name:8s}: {total} NaNs total", end="")
    if total:
        print(" →", nans[nans > 0].to_dict())
    else:
        print()

# ── timestamp gaps ────────────────────────────────────────────────────────────
print("\nTimestamp gap analysis (trades)")
gaps = trades["timestamp"].diff().dt.total_seconds().dropna()
print(f"  median gap : {gaps.median():.4f}s")
print(f"  p99 gap    : {gaps.quantile(0.99):.4f}s")
print(f"  p999 gap   : {gaps.quantile(0.999):.4f}s")
print(f"  max gap    : {gaps.max():.2f}s")
big_gaps = gaps[gaps > 10]
print(f"  gaps > 10s : {len(big_gaps)}")
for i in big_gaps.index[:8]:
    print(f"    {trades.loc[i-1,'timestamp']}  →  "
          f"{trades.loc[i,'timestamp']}  (+{gaps[i]:.1f}s)")

# ── price anomalies ───────────────────────────────────────────────────────────
print("\nPrice anomaly check (trades)")
ret = trades["price"].pct_change().abs()
spikes = ret[ret > 0.01]
print(f"  price range : {trades['price'].min():.0f} – {trades['price'].max():.0f}")
print(f"  tick spikes >1% : {len(spikes)}")
if len(spikes):
    print(trades.loc[spikes.index[:5], ["timestamp","price","amount"]].to_string())

# ── BBO spread sanity ─────────────────────────────────────────────────────────
spread_bps = (bbo["ask_price"] - bbo["bid_price"]) / bbo["bid_price"] * 1e4
print(f"\nBBO spread (bps):  min={spread_bps.min():.3f}  "
      f"median={spread_bps.median():.3f}  "
      f"p99={spread_bps.quantile(0.99):.3f}  "
      f"max={spread_bps.max():.2f}")
print(f"  negative spreads: {(spread_bps < 0).sum()}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. MARKOUT τ = 30s  (vectorised, no sample needed on train)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"Building mid & computing markout τ={TAU}s …")

# mid series (forward-fill)
mid = bbo[["timestamp","bid_price","ask_price"]].copy()
mid["mid"] = (mid["bid_price"] + mid["ask_price"]) / 2.0

mid_ts   = mid["timestamp"].values          # datetime64[ns]
mid_vals = mid["mid"].values                # float64

# sample 500k trades uniformly for speed + memory
rng       = np.random.default_rng(42)
n_sample  = min(500_000, len(trades))
sample_idx = np.sort(rng.choice(len(trades), n_sample, replace=False))
sample    = trades.iloc[sample_idx].copy()

trade_ts  = sample["timestamp"].values
future_ts = trade_ts + np.timedelta64(TAU, "s")

pos_entry = np.searchsorted(mid_ts, trade_ts,  side="right") - 1
pos_exit  = np.searchsorted(mid_ts, future_ts, side="right") - 1
pos_entry = np.clip(pos_entry, 0, len(mid_vals) - 1)
pos_exit  = np.clip(pos_exit,  0, len(mid_vals) - 1)

actual_lag = (mid_ts[pos_exit] - trade_ts) / np.timedelta64(1, "s")
valid      = (actual_lag >= TAU - 1) & (actual_lag <= TAU + 5)

sample["m_entry"] = mid_vals[pos_entry]
sample["m_exit"]  = mid_vals[pos_exit]
sample["valid"]   = valid
sample["s_i"]     = np.where(sample["side"] == "buy", 1, -1)
sample["w_i"]     = np.minimum(sample["price"] * sample["amount"], 100_000)
sample["pnl"]     = (
    -sample["s_i"] * (sample["m_exit"] - sample["price"]) / sample["price"] * 1e4
    + 0.5
)

vs = sample[sample["valid"]].copy()
wavg = np.average(vs["pnl"], weights=vs["w_i"])

print(f"  valid markouts : {len(vs):,} / {n_sample:,}")
print(f"\nMarkout PnL (bps) — {TAU}s horizon:")
print(vs["pnl"].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).to_string())
print(f"\n  Weighted avg PnL : {wavg:.4f} bps")
print(f"  % profitable     : {(vs['pnl']>0).mean()*100:.1f}%")
for side in ["buy","sell"]:
    sub = vs[vs["side"] == side]
    w   = np.average(sub["pnl"], weights=sub["w_i"])
    print(f"  side={side}: w-avg PnL = {w:.4f} bps  n={len(sub):,}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. LIQUIDATION DISTRIBUTION BY HOUR-OF-DAY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Liquidation analysis …")

liq["notional"] = liq["price"] * liq["amount"]
liq["hour"]     = liq["timestamp"].dt.hour
liq["date"]     = liq["timestamp"].dt.date

by_hour = liq.groupby(["source","hour"])["notional"].sum().unstack(0).fillna(0)
print("\nHourly liquidation notional by source (USD):")
print(by_hour.to_string())

daily_liq = liq.groupby("date")["notional"].sum()
print(f"\nDaily liquidation (USD):")
print(f"  mean   : ${daily_liq.mean():>14,.0f}")
print(f"  median : ${daily_liq.median():>14,.0f}")
print(f"  max    : ${daily_liq.max():>14,.0f}  ({daily_liq.idxmax()})")
print(f"  min    : ${daily_liq.min():>14,.0f}")

side_notional = liq.groupby("side")["notional"].sum()
print(f"\nLiquidation by side (USD):")
print(side_notional.to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 5. SUMMARY STATISTICS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Summary statistics (train period)")

trades["notional"] = trades["price"] * trades["amount"]
trades["date"]     = trades["timestamp"].dt.date
daily_tr = trades.groupby("date").agg(
    n_trades  = ("notional","count"),
    turnover  = ("notional","sum"),
)
print("\nDaily trade summary:")
print(daily_tr.describe().to_string())
print(f"\nAvg daily turnover : ${daily_tr['turnover'].mean():>14,.0f}")
print(f"Avg trades/day     : {daily_tr['n_trades'].mean():>14,.0f}")

liq_ratio = daily_liq.mean() / daily_tr["turnover"].mean()
print(f"Liq/Volume ratio   : {liq_ratio*100:.4f}%")

# 30s post-liq price move signal
liq_sorted = liq.sort_values("timestamp")
liq_ts_arr = liq_sorted["timestamp"].values
pos_liq    = np.searchsorted(mid_ts, liq_ts_arr, side="right") - 1
pos_liq    = np.clip(pos_liq, 0, len(mid_vals) - 1)
fut_liq_ts = liq_ts_arr + np.timedelta64(30, "s")
pos_fut    = np.searchsorted(mid_ts, fut_liq_ts, side="right") - 1
pos_fut    = np.clip(pos_fut, 0, len(mid_vals) - 1)

lag_ok = ((mid_ts[pos_fut] - liq_ts_arr) / np.timedelta64(1, "s")) >= 29
ret_30 = (mid_vals[pos_fut] - mid_vals[pos_liq]) / mid_vals[pos_liq] * 1e4  # bps
liq_sorted = liq_sorted.copy()
liq_sorted["ret_30s"] = ret_30
liq_sorted["lag_ok"]  = lag_ok
liq_v = liq_sorted[lag_ok]

print(f"\nLiquidation signal — mid return 30s after event (bps):")
for side in ["buy","sell"]:
    sub = liq_v[liq_v["side"] == side]["ret_30s"]
    print(f"  side={side}: mean={sub.mean():.3f}  median={sub.median():.3f}  n={len(sub):,}")


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Saving plots …")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("EDA: BTCUSDT Perp — Liquidation Filter", fontsize=14, fontweight="bold")

# (0,0) PnL distribution
ax = axes[0, 0]
clip = vs["pnl"].clip(-10, 10)
ax.hist(clip, bins=100, edgecolor="none", color="steelblue", alpha=0.8)
ax.axvline(0,    color="red",    lw=1.5, ls="--", label="zero")
ax.axvline(wavg, color="orange", lw=1.5, ls="-",  label=f"w-avg={wavg:.2f}")
ax.set_title(f"Markout PnL τ={TAU}s (bps, clipped ±10)")
ax.set_xlabel("bps"); ax.set_ylabel("count"); ax.legend(fontsize=8)

# (0,1) Hourly liquidation
ax = axes[0, 1]
hours = np.arange(24)
w = 0.4
for i, (src, color) in enumerate([("binance","steelblue"),("bybit","tomato")]):
    if src in by_hour.columns:
        ax.bar(hours + i*w, by_hour[src].reindex(hours, fill_value=0)/1e6,
               width=w, label=src, alpha=0.8, color=color)
ax.set_title("Liquidation notional by UTC hour")
ax.set_xlabel("Hour (UTC)"); ax.set_ylabel("Notional (M USD)")
ax.set_xticks(hours); ax.legend(fontsize=8)

# (0,2) Daily liquidation
ax = axes[0, 2]
dl_dates = pd.to_datetime(list(daily_liq.index))
ax.bar(dl_dates, daily_liq.values/1e6, color="tomato", alpha=0.8)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)
ax.set_title("Daily liquidation notional"); ax.set_ylabel("M USD")

# (1,0) BBO spread distribution
ax = axes[1, 0]
ax.hist(spread_bps.clip(0, 2), bins=80, color="seagreen", edgecolor="none", alpha=0.8)
ax.set_title("BBO spread (bps, clipped 0–2)")
ax.set_xlabel("bps"); ax.set_ylabel("count")

# (1,1) PnL by hour of day
ax = axes[1, 1]
vs["hour"] = vs["timestamp"].dt.hour
hourly_pnl = vs.groupby("hour").apply(
    lambda g: np.average(g["pnl"], weights=g["w_i"])
)
ax.bar(hourly_pnl.index, hourly_pnl.values, color="mediumpurple", alpha=0.8)
ax.axhline(0, color="red", lw=1, ls="--")
ax.set_title(f"Weighted avg markout PnL by UTC hour (τ={TAU}s)")
ax.set_xlabel("Hour (UTC)"); ax.set_ylabel("bps"); ax.set_xticks(range(24))

# (1,2) Post-liq return distribution
ax = axes[1, 2]
for side, color in [("buy","steelblue"),("sell","tomato")]:
    sub = liq_v[liq_v["side"] == side]["ret_30s"].clip(-20, 20)
    ax.hist(sub, bins=80, alpha=0.6, label=f"liq {side}", color=color, density=True)
ax.axvline(0, color="black", lw=1.5, ls="--")
ax.set_title("Mid return 30s after liquidation (bps)")
ax.set_xlabel("bps"); ax.set_ylabel("density"); ax.legend(fontsize=8)

plt.tight_layout()
fig.savefig(OUT / "eda_btcusdt.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {OUT / 'eda_btcusdt.png'}")
plt.close("all")

print("\nEDA complete.")

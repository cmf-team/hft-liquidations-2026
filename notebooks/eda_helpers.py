"""Helper functions for liquidation-signal EDA."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Paths — resolved relative to this file; override eda_helpers.DATA in the notebook if needed
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# Universe & horizons
SYMS = ["btcusdt", "ethusdt"]
HORIZONS = [30, 120, 300]  # seconds

# Constants from task description
US_PER_S = 1_000_000          # timestamps are microseconds
REBATE_BPS = 0.5              # maker rebate
W_CAP = 100_000               # clipped notional weight
TURNOVER_MIN = 500_000        # USD/day kept-turnover floor
BYBIT_LAG_US = 200_000        # +200 ms cross-exchange lag for Bybit
BATCH = 5_000_000             # parquet batch size for streaming

# Train / validation splits
TRAIN_START = pd.Timestamp("2025-12-01", tz="UTC")
TRAIN_END = pd.Timestamp("2026-01-31 23:59:59.999999", tz="UTC")
VAL_START = pd.Timestamp("2026-02-01", tz="UTC")
VAL_END = pd.Timestamp("2026-02-28 23:59:59.999999", tz="UTC")


def ts_to_dt(ts):
    """Convert int64 microsecond timestamps to UTC datetimes."""
    return pd.to_datetime(ts, unit="us", utc=True)


def parquet_stats(path: Path) -> dict:
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    meta = pf.metadata
    return {
        "file": path.name,
        "rows": meta.num_rows,
        "size_mb": path.stat().st_size / 1e6,
        "columns": [schema.field(i).name for i in range(len(schema))],
    }


def parquet_ts_range(path: Path):
    """Min/max timestamp from parquet row-group statistics (no full scan)."""
    pf = pq.ParquetFile(path)
    mins, maxs = [], []
    for i in range(pf.metadata.num_row_groups):
        stats = pf.metadata.row_group(i).column(0).statistics
        if stats and stats.has_min_max:
            mins.append(stats.min)
            maxs.append(stats.max)
    return int(min(mins)), int(max(maxs))


def quality_sample(sym: str, kind: str, sub: str, cols: list) -> dict:
    """Quality checks on head + tail samples plus full-file row count."""
    path = DATA / sub / f"perp_{sym}.parquet"
    pf = pq.ParquetFile(path)
    tmin, tmax = parquet_ts_range(path)
    head = next(pf.iter_batches(batch_size=500_000, columns=cols)).to_pandas()
    tail = pf.read_row_group(pf.metadata.num_row_groups - 1, columns=cols).to_pandas().tail(500_000)
    df = pd.concat([head, tail], ignore_index=True)

    nans = {c: int(df[c].isna().sum()) for c in cols}
    ts = df.sort_values("timestamp")["timestamp"].to_numpy()
    diff = np.diff(ts)

    out = {
        "symbol": sym,
        "kind": kind,
        "rows_total": pf.metadata.num_rows,
        "ts_min": str(ts_to_dt(pd.Series([tmin])).iloc[0]),
        "ts_max": str(ts_to_dt(pd.Series([tmax])).iloc[0]),
        "sample_n": len(df),
        **{f"nan_{c}": v for c, v in nans.items()},
        "gaps_over_60s": int((diff > 60 * US_PER_S).sum()),
        "non_monotonic": int((diff < 0).sum()),
        "duplicate_ts": int((diff == 0).sum()),
    }

    if kind == "bbo":
        out["empty_levels"] = int(((df["bid_amount"] <= 0) | (df["ask_amount"] <= 0)).sum())
        out["crossed_book"] = int((df["bid_price"] >= df["ask_price"]).sum())
        mid = (df["bid_price"] + df["ask_price"]) / 2
        sp = (df["ask_price"] - df["bid_price"]) / mid * 1e4
        out["spread_mean_bps"] = float(sp.mean())
        out["spread_p99_bps"] = float(sp.quantile(0.99))
        out["spread_max_bps"] = float(sp.max())

    if kind == "trades":
        out["zero_price_or_amount"] = int(((df["price"] <= 0) | (df["amount"] <= 0)).sum())
        out["side_buy"] = int((df["side"] == "buy").sum())
        out["side_sell"] = int((df["side"] == "sell").sum())

    return out


def check_duplicate_ts_contiguous(sym: str, n_rows: int = 2_000_000) -> dict:
    """Measure duplicate timestamps within a single sorted contiguous batch."""
    pf = pq.ParquetFile(DATA / "binance_trades" / f"perp_{sym}.parquet")
    df = next(pf.iter_batches(batch_size=n_rows, columns=["timestamp"])).to_pandas()
    ts = df["timestamp"].sort_values().to_numpy()
    diff = np.diff(ts)
    return {
        "symbol": sym,
        "n_rows": len(ts),
        "pct_duplicate_ts": float((diff == 0).mean() * 100),
        "gaps_over_60s": int((diff > 60 * US_PER_S).sum()),
        "max_gap_s": float(diff.max() / US_PER_S),
    }


def load_liquidations(sym: str, source: str) -> pd.DataFrame:
    """Load liquidations; shift Bybit timestamps by +200 ms."""
    if source == "binance":
        path = DATA / "binance_liquidations" / f"perp_{sym}.parquet"
        lag = 0
    else:
        path = DATA / "bybit_liquidations" / f"{sym}.parquet"
        lag = BYBIT_LAG_US
    df = pd.read_parquet(path)
    df["timestamp"] = df["timestamp"] + lag
    df["dt"] = ts_to_dt(df["timestamp"])
    df["notional"] = df["price"] * df["amount"]
    return df.sort_values("timestamp").reset_index(drop=True)


def detect_liq_clusters(liq: pd.DataFrame, gap_s: float = 5.0, min_events: int = 3) -> pd.DataFrame:
    """Single-linkage time clustering: events within gap_s belong to the same cluster."""
    ts = liq["timestamp"].values
    gap_us = gap_s * US_PER_S
    cluster_id = 0
    clusters = [0]
    for i in range(1, len(ts)):
        if ts[i] - ts[i - 1] > gap_us:
            cluster_id += 1
        clusters.append(cluster_id)

    tmp = liq.assign(cluster=clusters)
    tmp["buy_notional"] = np.where(tmp["side"] == "buy", tmp["notional"], 0.0)
    tmp["sell_notional"] = np.where(tmp["side"] == "sell", tmp["notional"], 0.0)

    agg = (
        tmp.groupby("cluster")
        .agg(
            start_ts=("timestamp", "min"),
            end_ts=("timestamp", "max"),
            n_events=("timestamp", "count"),
            total_notional=("notional", "sum"),
            buy_notional=("buy_notional", "sum"),
            sell_notional=("sell_notional", "sum"),
        )
        .reset_index()
    )
    agg["duration_s"] = (agg["end_ts"] - agg["start_ts"]) / US_PER_S
    agg["start_dt"] = ts_to_dt(agg["start_ts"])
    return agg[agg["n_events"] >= min_events].sort_values("total_notional", ascending=False)


def turnover(split_name, start=None, end=None) -> dict:
    """Compute daily clipped turnover and minimum kept share for the constraint."""
    daily = defaultdict(float)
    for sym in SYMS:
        pf = pq.ParquetFile(DATA / "binance_trades" / f"perp_{sym}.parquet")
        for batch in pf.iter_batches(batch_size=BATCH, columns=["timestamp", "price", "amount"]):
            df = batch.to_pandas()
            dt = ts_to_dt(df["timestamp"])
            if start is not None:
                mask = (dt >= start) & (dt <= end)
                if not mask.any():
                    continue
                df = df.loc[mask]
                dt = dt.loc[mask]
            df = df.assign(w=np.minimum(df["price"] * df["amount"], W_CAP), day=dt.dt.floor("D"))
            for d, v in df.groupby("day")["w"].sum().items():
                daily[d] += float(v)

    s = pd.Series(daily).sort_index()
    avg = float(s.mean())
    return {
        "split": split_name,
        "n_days": len(s),
        "avg_daily_turnover_usd": avg,
        "min_daily_usd": float(s.min()),
        "max_daily_usd": float(s.max()),
        "min_uniform_kept_share": TURNOVER_MIN / avg,
        "worst_day_min_kept_share": float((TURNOVER_MIN / s).clip(upper=1.0).max()),
        "days_below_500k": int((s < TURNOVER_MIN).sum()),
    }


def intraday_event_counts(sym: str, kind: str) -> pd.Series:
    """Event counts by UTC hour-of-day (0–23). kind: trades | bbo | liq_binance."""
    counts = np.zeros(24, dtype=np.int64)

    if kind == "liq_binance":
        df = load_liquidations(sym, "binance")
        for hour, n in df["dt"].dt.hour.value_counts().items():
            counts[int(hour)] += int(n)
        return pd.Series(counts, index=range(24))

    if kind == "trades":
        path = DATA / "binance_trades" / f"perp_{sym}.parquet"
    elif kind == "bbo":
        path = DATA / "binance_booktickers" / f"perp_{sym}.parquet"
    else:
        raise ValueError(f"unknown kind: {kind}")

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=BATCH, columns=["timestamp"]):
        hours = ts_to_dt(batch.to_pandas()["timestamp"]).dt.hour
        for hour, n in hours.value_counts().items():
            counts[int(hour)] += int(n)

    return pd.Series(counts, index=range(24))


def intraday_liq_notional_by_hour(sym: str, source: str) -> pd.Series:
    """Sum liquidation notional by UTC hour-of-day (0–23). source: binance | bybit."""
    df = load_liquidations(sym, source)
    vol = df.groupby(df["dt"].dt.hour)["notional"].sum()
    return vol.reindex(range(24), fill_value=0.0)


def intraday_trade_turnover_by_hour(sym: str, clipped: bool = True) -> pd.Series:
    """Sum Binance trade turnover by UTC hour-of-day (0–23), pooled over the sample."""
    totals = np.zeros(24, dtype=np.float64)
    pf = pq.ParquetFile(DATA / "binance_trades" / f"perp_{sym}.parquet")
    for batch in pf.iter_batches(batch_size=BATCH, columns=["timestamp", "price", "amount"]):
        df = batch.to_pandas()
        notional = df["price"].values * df["amount"].values
        w = np.minimum(notional, W_CAP) if clipped else notional
        hours = ts_to_dt(df["timestamp"]).dt.hour
        for hour, val in pd.DataFrame({"hour": hours, "w": w}).groupby("hour")["w"].sum().items():
            totals[int(hour)] += float(val)
    return pd.Series(totals, index=range(24))


def hourly_bbo_mid(sym: str) -> pd.Series:
    """Last BBO mid per UTC hour (streaming over book ticker updates)."""
    last = {}
    pf = pq.ParquetFile(DATA / "binance_booktickers" / f"perp_{sym}.parquet")
    for batch in pf.iter_batches(batch_size=BATCH, columns=["timestamp", "bid_price", "ask_price"]):
        df = batch.to_pandas()
        df["mid"] = (df["bid_price"] + df["ask_price"]) / 2
        df["hour"] = ts_to_dt(df["timestamp"]).dt.floor("h")
        for hour, grp in df.groupby("hour"):
            row = grp.iloc[-1]
            ts, mid = int(row["timestamp"]), float(row["mid"])
            if hour not in last or ts >= last[hour][0]:
                last[hour] = (ts, mid)
    return pd.Series({h: v[1] for h, v in last.items()}).sort_index()


def load_bbo_mid(sym: str):
    """Load sorted BBO mid prices for markout lookup."""
    ts_parts, mid_parts = [], []
    pf = pq.ParquetFile(DATA / "binance_booktickers" / f"perp_{sym}.parquet")
    for batch in pf.iter_batches(batch_size=BATCH, columns=["timestamp", "bid_price", "ask_price"]):
        df = batch.to_pandas()
        ts_parts.append(df["timestamp"].values)
        mid_parts.append(((df["bid_price"] + df["ask_price"]) / 2).astype(np.float32).values)
    ts = np.concatenate(ts_parts)
    mid = np.concatenate(mid_parts)
    order = np.argsort(ts, kind="mergesort")
    return ts[order], mid[order]


def markout(sym: str, bbo_ts: np.ndarray, bbo_mid: np.ndarray) -> dict:
    """Streaming maker markout for all horizons."""
    bbo_max = bbo_ts[-1]
    stats = {h: {"tw": 0.0, "twp": 0.0, "n": 0, "excl": 0, "samples": []} for h in HORIZONS}
    pf = pq.ParquetFile(DATA / "binance_trades" / f"perp_{sym}.parquet")

    for bi, batch in enumerate(pf.iter_batches(batch_size=BATCH, columns=["timestamp", "side", "price", "amount"])):
        df = batch.to_pandas()
        ts = df["timestamp"].values
        p = df["price"].values
        amt = df["amount"].values
        s = np.where(df["side"].values == "buy", 1, -1)  # +1 taker buy => maker sell
        w = np.minimum(p * amt, W_CAP)

        for h in HORIZONS:
            tgt = ts + h * US_PER_S
            valid = tgt <= bbo_max
            stats[h]["excl"] += int((~valid).sum())
            if not valid.any():
                continue
            idx = np.searchsorted(bbo_ts, tgt[valid], side="right") - 1
            idx = np.clip(idx, 0, len(bbo_ts) - 1)
            pv = p[valid]
            pnl = -s[valid] * (bbo_mid[idx] - pv) / pv * 1e4 + REBATE_BPS
            wv = w[valid]
            stats[h]["tw"] += float(wv.sum())
            stats[h]["twp"] += float((wv * pnl).sum())
            stats[h]["n"] += len(pnl)
            if len(stats[h]["samples"]) < 300_000:
                stats[h]["samples"].extend(pnl[:3000].tolist())

        if bi % 20 == 0:
            print(f"  {sym}: batch {bi}...")
        del df

    out = {}
    for h in HORIZONS:
        st = stats[h]
        arr = np.array(st["samples"]) if st["samples"] else np.array([0.0])
        out[f"{h}s"] = {
            "n_trades": st["n"],
            "n_excluded": st["excl"],
            "avg_pnl_bps": st["twp"] / st["tw"] if st["tw"] else 0.0,
            "total_pnl_bps_weighted": st["twp"],
            "pnl_distribution_bps": {
                "p01": float(np.percentile(arr, 1)),
                "p05": float(np.percentile(arr, 5)),
                "p25": float(np.percentile(arr, 25)),
                "p50": float(np.percentile(arr, 50)),
                "p75": float(np.percentile(arr, 75)),
                "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)),
            },
        }
    return out

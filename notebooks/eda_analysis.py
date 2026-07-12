#!/usr/bin/env python3
"""Memory-efficient EDA for liquidation signal dataset."""
import gc
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

DATA = Path("/home/andrey/IPython/liq/data")
SYMS = ["btcusdt", "ethusdt"]
HORIZONS = [30, 120, 300]
US_PER_S = 1_000_000
REBATE_BPS = 0.5
W_CAP = 100_000
TURNOVER_MIN = 500_000
BYBIT_LAG_US = 200_000
BATCH = 2_000_000

TRAIN_START = pd.Timestamp("2025-12-01", tz="UTC")
TRAIN_END = pd.Timestamp("2026-01-31 23:59:59.999999", tz="UTC")
VAL_START = pd.Timestamp("2026-02-01", tz="UTC")
VAL_END = pd.Timestamp("2026-02-28 23:59:59.999999", tz="UTC")


def ts_to_dt(ts):
    return pd.to_datetime(ts, unit="us", utc=True)


def parquet_stats(path: Path) -> dict:
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    meta = pf.metadata
    return {
        "rows": meta.num_rows,
        "columns": [schema.field(i).name for i in range(len(schema))],
        "size_mb": path.stat().st_size / 1e6,
    }


def iter_batches(path: Path, columns=None, batch_size=BATCH):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pandas()


def scan_quality_large(path: Path, kind: str) -> dict:
    """Stream through large parquet for quality stats."""
    out = {
        "kind": kind,
        "n_rows": 0,
        "nan_counts": {},
        "non_monotonic_ts": 0,
        "duplicate_ts": 0,
        "gaps_over_60s": 0,
        "max_gap_s": 0.0,
        "gap_samples_s": [],
        "date_min_ts": None,
        "date_max_ts": None,
    }
    gap_us = 60 * US_PER_S
    prev_ts = None
    cols = None

    for df in iter_batches(path):
        out["n_rows"] += len(df)
        if cols is None:
            cols = list(df.columns)
            out["nan_counts"] = {c: 0 for c in cols}

        for c in cols:
            out["nan_counts"][c] += int(df[c].isna().sum())

        ts = df["timestamp"].values
        if out["date_min_ts"] is None or ts[0] < out["date_min_ts"]:
            if prev_ts is None:
                out["date_min_ts"] = int(ts[0])
        out["date_max_ts"] = int(ts[-1])

        if kind == "bbo":
            empty_bid = ((df["bid_amount"] <= 0) | (df["bid_price"] <= 0)).sum()
            empty_ask = ((df["ask_amount"] <= 0) | (df["ask_price"] <= 0)).sum()
            crossed = (df["bid_price"] >= df["ask_price"]).sum()
            zero_spread = (df["bid_price"] == df["ask_price"]).sum()
            for k, v in [
                ("empty_bid", empty_bid),
                ("empty_ask", empty_ask),
                ("crossed_book", crossed),
                ("zero_spread", zero_spread),
            ]:
                out[k] = out.get(k, 0) + int(v)

            mid = (df["bid_price"] + df["ask_price"]) / 2
            spread_bps = (df["ask_price"] - df["bid_price"]) / mid * 1e4
            if "spread_sum" not in out:
                out["spread_sum"] = 0.0
                out["spread_n"] = 0
                out["spread_max"] = 0.0
                out["mid_jump_over_50bps"] = 0
            out["spread_sum"] += float(spread_bps.sum())
            out["spread_n"] += len(spread_bps)
            out["spread_max"] = max(out["spread_max"], float(spread_bps.max()))

            if prev_ts is not None:
                prev_mid = out.get("_prev_mid")
                if prev_mid is not None:
                    chg = abs(mid.iloc[0] - prev_mid) / prev_mid * 1e4
                    if chg > 50:
                        out["mid_jump_over_50bps"] += 1
            mid_chg = mid.pct_change().abs() * 1e4
            out["mid_jump_over_50bps"] += int((mid_chg > 50).sum())
            out["_prev_mid"] = float(mid.iloc[-1])

        if kind == "trades":
            notional = df["price"] * df["amount"]
            if "notional_sum" not in out:
                out["notional_sum"] = 0.0
                out["notional_max"] = 0.0
                out["zero_amount"] = 0
                out["zero_price"] = 0
                out["side_buy"] = 0
                out["side_sell"] = 0
            out["notional_sum"] += float(notional.sum())
            out["notional_max"] = max(out["notional_max"], float(notional.max()))
            out["zero_amount"] += int((df["amount"] <= 0).sum())
            out["zero_price"] += int((df["price"] <= 0).sum())
            out["side_buy"] += int((df["side"] == "buy").sum())
            out["side_sell"] += int((df["side"] == "sell").sum())

            # skip per-day histogram in streaming pass (expensive on 700M+ rows)

        # timestamp checks across batch boundary
        ts_series = pd.Series(ts)
        if prev_ts is not None:
            if ts[0] < prev_ts:
                out["non_monotonic_ts"] += 1
            if ts[0] == prev_ts:
                out["duplicate_ts"] += 1
            gap = ts[0] - prev_ts
            if gap > gap_us:
                out["gaps_over_60s"] += 1
                out["max_gap_s"] = max(out["max_gap_s"], gap / US_PER_S)
                if len(out["gap_samples_s"]) < 20:
                    out["gap_samples_s"].append(gap / US_PER_S)

        diff = ts_series.diff()
        out["non_monotonic_ts"] += int((diff < 0).sum())
        out["duplicate_ts"] += int((diff == 0).sum())
        big_gaps = diff[diff > gap_us]
        out["gaps_over_60s"] += int(len(big_gaps))
        if len(big_gaps):
            out["max_gap_s"] = max(out["max_gap_s"], float(big_gaps.max() / US_PER_S))
            for g in big_gaps.nlargest(5):
                if len(out["gap_samples_s"]) < 20:
                    out["gap_samples_s"].append(float(g / US_PER_S))

        prev_ts = int(ts[-1])
        del df

    out["date_min"] = str(ts_to_dt(pd.Series([out["date_min_ts"]])).iloc[0])
    out["date_max"] = str(ts_to_dt(pd.Series([out["date_max_ts"]])).iloc[0])

    if kind == "bbo" and out.get("spread_n"):
        out["spread_bps"] = {
            "mean": out["spread_sum"] / out["spread_n"],
            "max": out["spread_max"],
        }
    if kind == "trades" and out["n_rows"]:
        out["notional"] = {
            "mean": out["notional_sum"] / out["n_rows"],
            "max": out["notional_max"],
        }
        out["side_counts"] = {"buy": out["side_buy"], "sell": out["side_sell"]}
    return out


def load_bbo_mid(path: Path):
    """Load only timestamp + mid from BBO."""
    mids = []
    ts_all = []
    for df in iter_batches(path, columns=["timestamp", "bid_price", "ask_price"]):
        mid = ((df["bid_price"].values + df["ask_price"].values) / 2).astype(np.float32)
        ts_all.append(df["timestamp"].values)
        mids.append(mid)
    ts = np.concatenate(ts_all)
    mid = np.concatenate(mids)
    order = np.argsort(ts, kind="mergesort")
    return ts[order], mid[order]


def markout_stream_all_horizons(trades_path: Path, bbo_ts: np.ndarray, bbo_mid: np.ndarray) -> dict:
    bbo_max = bbo_ts[-1]
    stats = {h: {"total_w": 0.0, "total_wp": 0.0, "n": 0, "n_excluded": 0, "pnl_samples": []} for h in HORIZONS}

    for df in iter_batches(trades_path, columns=["timestamp", "side", "price", "amount"]):
        ts = df["timestamp"].values
        p = df["price"].values
        amt = df["amount"].values
        side = df["side"].values
        s = np.where(side == "buy", 1, -1)
        w = np.minimum(p * amt, W_CAP)

        for h in HORIZONS:
            target = ts + h * US_PER_S
            valid = target <= bbo_max
            stats[h]["n_excluded"] += int((~valid).sum())
            if not valid.any():
                continue
            idx = np.searchsorted(bbo_ts, target[valid], side="right") - 1
            idx = np.clip(idx, 0, len(bbo_ts) - 1)
            m = bbo_mid[idx]
            pv = p[valid]
            sv = s[valid]
            wv = w[valid]
            pnl = -sv * (m - pv) / pv * 1e4 + REBATE_BPS
            stats[h]["total_w"] += float(wv.sum())
            stats[h]["total_wp"] += float((wv * pnl).sum())
            stats[h]["n"] += len(pnl)
            if len(stats[h]["pnl_samples"]) < 200_000:
                stats[h]["pnl_samples"].extend(pnl[:2000].tolist())
        del df

    out = {}
    for h in HORIZONS:
        st = stats[h]
        pnl_arr = np.array(st["pnl_samples"]) if st["pnl_samples"] else np.array([0.0])
        out[f"{h}s"] = {
            "n_trades": st["n"],
            "n_excluded_beyond_bbo": st["n_excluded"],
            "avg_pnl_bps": float(st["total_wp"] / st["total_w"]) if st["total_w"] else 0.0,
            "total_pnl_bps_weighted": float(st["total_wp"]),
            "pnl_distribution_bps": {
                "p01": float(np.percentile(pnl_arr, 1)),
                "p05": float(np.percentile(pnl_arr, 5)),
                "p25": float(np.percentile(pnl_arr, 25)),
                "p50": float(np.percentile(pnl_arr, 50)),
                "p75": float(np.percentile(pnl_arr, 75)),
                "p95": float(np.percentile(pnl_arr, 95)),
                "p99": float(np.percentile(pnl_arr, 99)),
                "mean_sample": float(pnl_arr.mean()),
                "std_sample": float(pnl_arr.std()),
            },
        }
    return out


def turnover_stream(trades_paths, start=None, end=None) -> dict:
    daily = {}
    total_w = 0.0
    for path in trades_paths:
        for df in iter_batches(path, columns=["timestamp", "price", "amount"]):
            dt = ts_to_dt(df["timestamp"])
            if start is not None:
                mask = (dt >= start) & (dt <= end)
                if not mask.any():
                    continue
                df = df.loc[mask]
                dt = dt.loc[mask]
            w = np.minimum(df["price"].values * df["amount"].values, W_CAP)
            days = dt.dt.floor("D")
            for d, wi in zip(days, w):
                daily[d] = daily.get(d, 0.0) + float(wi)
            total_w += float(w.sum())
            del df

    s = pd.Series(daily).sort_index()
    avg_daily = float(s.mean()) if len(s) else 0.0
    min_share = TURNOVER_MIN / avg_daily if avg_daily else np.nan
    min_share_per_day = (TURNOVER_MIN / s).clip(upper=1.0) if len(s) else pd.Series(dtype=float)
    return {
        "n_days": len(s),
        "avg_daily_clipped_turnover_usd": avg_daily,
        "min_daily_usd": float(s.min()) if len(s) else 0.0,
        "max_daily_usd": float(s.max()) if len(s) else 0.0,
        "total_clipped_turnover_usd": total_w,
        "min_uniform_kept_share_for_500k_day": float(min_share),
        "max_uniform_filter_share": float(1 - min_share) if not np.isnan(min_share) else None,
        "days_below_500k_even_if_keep_all": int((s < TURNOVER_MIN).sum()) if len(s) else 0,
        "min_kept_share_worst_day": float(min_share_per_day.max()) if len(s) else None,
        "min_kept_share_p95_day": float(min_share_per_day.quantile(0.95)) if len(s) else None,
    }


def detect_liq_clusters(liq: pd.DataFrame, gap_s=5.0, min_events=3) -> pd.DataFrame:
    df = liq.sort_values("timestamp").reset_index(drop=True)
    df["notional"] = df["price"] * df["amount"]
    ts = df["timestamp"].values
    gap_us = gap_s * US_PER_S
    cluster_id = 0
    clusters = [0]
    for i in range(1, len(ts)):
        if ts[i] - ts[i - 1] > gap_us:
            cluster_id += 1
        clusters.append(cluster_id)
    df["cluster"] = clusters
    df["buy_notional"] = np.where(df["side"] == "buy", df["notional"], 0.0)
    df["sell_notional"] = np.where(df["side"] == "sell", df["notional"], 0.0)
    agg = (
        df.groupby("cluster")
        .agg(
            start_ts=("timestamp", "min"),
            n_events=("timestamp", "count"),
            total_notional=("notional", "sum"),
            buy_notional=("buy_notional", "sum"),
            sell_notional=("sell_notional", "sum"),
            duration_us=("timestamp", lambda x: x.max() - x.min()),
        )
        .reset_index()
    )
    agg["duration_s"] = agg["duration_us"] / US_PER_S
    agg["start_dt"] = ts_to_dt(agg["start_ts"])
    return agg[agg["n_events"] >= min_events].sort_values("total_notional", ascending=False)


def load_liq(path, bybit=False):
    df = pd.read_parquet(path)
    if bybit:
        df["timestamp"] = df["timestamp"] + BYBIT_LAG_US
    df["dt"] = ts_to_dt(df["timestamp"])
    return df


def main():
    results = {}

    print("=" * 60)
    print("1. FILES")
    print("=" * 60)
    results["files"] = {}
    for sub, pat in [
        ("binance_trades", "perp_{sym}.parquet"),
        ("binance_booktickers", "perp_{sym}.parquet"),
        ("binance_liquidations", "perp_{sym}.parquet"),
    ]:
        for sym in SYMS:
            p = DATA / sub / pat.format(sym=sym)
            results["files"][str(p)] = parquet_stats(p)
            print(f"  {p.name}: {results['files'][str(p)]['rows']:,} rows")

    for sym in SYMS:
        p = DATA / "bybit_liquidations" / f"{sym}.parquet"
        results["files"][str(p)] = parquet_stats(p)
        print(f"  {p.name}: {results['files'][str(p)]['rows']:,} rows")

    print("\n" + "=" * 60)
    print("2. DATA QUALITY (streaming)")
    print("=" * 60)
    results["quality"] = {}
    for sym in SYMS:
        for kind, sub in [("trades", "binance_trades"), ("bbo", "binance_booktickers")]:
            path = DATA / sub / f"perp_{sym}.parquet"
            print(f"  scanning {sym} {kind}...")
            q = scan_quality_large(path, kind)
            results["quality"][f"{sym}_{kind}"] = q
            print(f"    rows={q['n_rows']:,}, NaNs={q['nan_counts']}, gaps>60s={q['gaps_over_60s']}, max_gap={q['max_gap_s']:.0f}s")
            if kind == "bbo":
                print(f"    empty_bid={q.get('empty_bid',0)}, crossed={q.get('crossed_book',0)}, spread_mean={q.get('spread_bps',{}).get('mean',0):.3f} bps")
            gc.collect()

        for src, sub, bybit in [
            ("binance", "binance_liquidations", False),
            ("bybit", "bybit_liquidations", True),
        ]:
            path = DATA / sub / (f"{sym}.parquet" if bybit else f"perp_{sym}.parquet")
            df = load_liq(path, bybit=bybit)
            q = {
                "n_rows": len(df),
                "nan_counts": {c: int(df[c].isna().sum()) for c in df.columns if c != "dt"},
                "date_min": str(df["dt"].min()),
                "date_max": str(df["dt"].max()),
                "side_counts": df["side"].value_counts().to_dict(),
                "total_notional_usd": float((df["price"] * df["amount"]).sum()),
            }
            ts_diff = df["timestamp"].diff()
            q["gaps_over_60s"] = int((ts_diff > 60 * US_PER_S).sum())
            results["quality"][f"{sym}_liq_{src}"] = q
            print(f"    liq {src}: {len(df):,} events, ${q['total_notional_usd']:,.0f}")

    print("\n" + "=" * 60)
    print("3. MARKOUT")
    print("=" * 60)
    results["markout"] = {}
    combined = {f"{h}s": {"total_wp": 0.0, "total_w": 0.0, "n": 0} for h in HORIZONS}

    for sym in SYMS:
        print(f"  loading BBO mid {sym}...", flush=True)
        bbo_ts, bbo_mid = load_bbo_mid(DATA / "binance_booktickers" / f"perp_{sym}.parquet")
        trades_path = DATA / "binance_trades" / f"perp_{sym}.parquet"
        print(f"    markout {sym} all horizons...", flush=True)
        sym_m = markout_stream_all_horizons(trades_path, bbo_ts, bbo_mid)
        results["markout"][sym] = sym_m
        for h in HORIZONS:
            m = sym_m[f"{h}s"]
            tw = m["total_pnl_bps_weighted"] / m["avg_pnl_bps"] if m["avg_pnl_bps"] else 0.0
            combined[f"{h}s"]["total_wp"] += m["total_pnl_bps_weighted"]
            combined[f"{h}s"]["total_w"] += tw
            combined[f"{h}s"]["n"] += m["n_trades"]
            print(f"      τ={h}s: n={m['n_trades']:,}, avg={m['avg_pnl_bps']:.3f} bps", flush=True)
        del bbo_ts, bbo_mid
        gc.collect()

    results["markout"]["combined"] = {}
    for h in HORIZONS:
        c = combined[f"{h}s"]
        results["markout"]["combined"][f"{h}s"] = {
            "n_trades": c["n"],
            "avg_pnl_bps": c["total_wp"] / c["total_w"] if c["total_w"] else 0.0,
            "total_pnl_bps_weighted": c["total_wp"],
        }

    print("\n" + "=" * 60)
    print("4. LIQUIDATIONS")
    print("=" * 60)
    results["liquidations"] = {}
    for sym in SYMS:
        results["liquidations"][sym] = {}
        for src, sub, bybit in [
            ("binance", "binance_liquidations", False),
            ("bybit", "bybit_liquidations", True),
        ]:
            path = DATA / sub / (f"{sym}.parquet" if bybit else f"perp_{sym}.parquet")
            df = load_liq(path, bybit=bybit)
            n_days = df["dt"].dt.floor("D").nunique()
            stats = {
                "n_events": len(df),
                "events_per_day": len(df) / n_days,
                "total_notional_usd": float((df["price"] * df["amount"]).sum()),
                "side_counts": df["side"].value_counts().to_dict(),
            }
            for gap in [1, 5, 10, 30]:
                casc = detect_liq_clusters(df, gap_s=gap, min_events=3)
                big = casc[casc["total_notional"] >= 100_000]
                stats[f"clusters_ge3_gap{gap}s"] = len(casc)
                stats[f"cascades_ge100k_gap{gap}s"] = len(big)
                if gap == 5 and len(casc):
                    stats["top5_cascades_gap5s"] = casc.head(5)[
                        ["start_dt", "n_events", "total_notional", "duration_s", "buy_notional", "sell_notional"]
                    ].astype(str).to_dict("records")
            results["liquidations"][sym][src] = stats
            print(f"  {sym} {src}: {stats['n_events']:,} liq, ${stats['total_notional_usd']:,.0f}, "
                  f"clusters(5s,≥3)={stats['clusters_ge3_gap5s']}")

    print("\n" + "=" * 60)
    print("5. TURNOVER CONSTRAINT")
    print("=" * 60)
    paths = [DATA / "binance_trades" / f"perp_{sym}.parquet" for sym in SYMS]
    results["turnover"] = {}
    for name, start, end in [
        ("full", None, None),
        ("train", TRAIN_START, TRAIN_END),
        ("val", VAL_START, VAL_END),
    ]:
        tc = turnover_stream(paths, start=start, end=end)
        results["turnover"][name] = tc
        print(f"  {name}: avg_daily=${tc['avg_daily_clipped_turnover_usd']:,.0f}, "
              f"min_kept_share={tc['min_uniform_kept_share_for_500k_day']:.4f}, "
              f"worst_day_kept_share={tc['min_kept_share_worst_day']:.4f}")

    out = Path("/home/andrey/IPython/liq/eda_results.json")

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        raise TypeError

    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=default)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()

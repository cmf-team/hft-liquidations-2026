"""Helpers for markout_lgbm.ipynb — features + LightGBM markout prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from eda_helpers import (
    BATCH,
    DATA,
    REBATE_BPS,
    TRAIN_END,
    TRAIN_START,
    US_PER_S,
    VAL_END,
    VAL_START,
    W_CAP,
    ts_to_dt,
)

BASE_FEATURE_COLS = [
    "spread_bps",
    "imbalance_rel",
    "microprice_dev_rel",
    "log_notional",
    "side_sign",
    "hour_utc",
    "trade_edge_bps",
    "mid_ret_10s_bps",
    "mid_ret_30s_bps",
    "flow_imb_10s",
    "flow_imb_30s",
    "flow_count_10s",
    "flow_count_30s",
]

FEATURE_COLS = BASE_FEATURE_COLS

DEFAULT_LGBM_PARAMS = dict(
    objective="huber",
    n_estimators=800,
    learning_rate=0.02,
    max_depth=5,
    num_leaves=31,
    min_child_samples=300,
    subsample=0.75,
    colsample_bytree=0.75,
    reg_alpha=2.0,
    reg_lambda=10.0,
    random_state=42,
    verbose=-1,
)

DEFAULT_LAMBDARANK_PARAMS = dict(
    objective="lambdarank",
    metric="ndcg",
    ndcg_eval_at=[10, 50],
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    random_state=42,
    verbose=-1,
)

MARKOUT_CLIP_BPS = 40.0
DEFAULT_N_DAYS = {"train": 24, "validation": 12}
RANK_N_RELEVANCE_BINS = 5
RANK_GROUP_BUCKET_S = 300  # 5-minute query groups per symbol


def _split_bounds(split: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    if split == "train":
        return TRAIN_START, TRAIN_END
    if split == "validation":
        return VAL_START, VAL_END
    raise ValueError(f"unknown split: {split}")


def _eligible_row_groups(pf: pq.ParquetFile, start_us: int, end_us: int) -> list[int]:
    out = []
    for i in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(i).column(0).statistics
        if st and st.has_min_max and int(st.max) >= start_us and int(st.min) <= end_us:
            out.append(i)
    return out


def _random_days(split: str, n_days: int, seed: int) -> list[pd.Timestamp]:
    start, end = _split_bounds(split)
    days = pd.date_range(start.normalize(), end.normalize(), freq="D", tz="UTC")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(days), size=min(n_days, len(days)), replace=False)
    return sorted(days[pick].tolist())


def sample_trades_uniform(
    sym: str,
    split: str,
    target: int,
    n_days: int = 14,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample trades uniformly over random days inside the split (fast + time coverage)."""
    start, end = _split_bounds(split)
    start_us = int(start.timestamp() * US_PER_S)
    end_us = int(end.timestamp() * US_PER_S)
    days = _random_days(split, n_days, seed)
    per_day = max(1, target // len(days))

    path = DATA / "binance_trades" / f"perp_{sym}.parquet"
    pf = pq.ParquetFile(path)
    eligible = set(_eligible_row_groups(pf, start_us, end_us))
    cols = ["timestamp", "side", "price", "amount"]
    rng = np.random.default_rng(seed)
    parts = []

    for day in days:
        day_start = int(day.timestamp() * US_PER_S)
        day_end = int((day + pd.Timedelta(days=1)).timestamp() * US_PER_S) - 1
        day_rows: list[dict] = []
        for rg_i in eligible:
            if len(day_rows) >= per_day:
                break
            st = pf.metadata.row_group(rg_i).column(0).statistics
            if not st or not st.has_min_max:
                continue
            if int(st.max) < day_start or int(st.min) > day_end:
                continue
            df = pf.read_row_group(rg_i, columns=cols).to_pandas()
            mask = (df["timestamp"] >= day_start) & (df["timestamp"] <= day_end)
            if not mask.any():
                continue
            sub = df.loc[mask]
            if len(sub) > per_day:
                sub = sub.sample(per_day, random_state=int(rng.integers(0, 2**31 - 1)))
            for row in sub.itertuples(index=False):
                day_rows.append(
                    {
                        "timestamp": int(row.timestamp),
                        "side": row.side,
                        "price": float(row.price),
                        "amount": float(row.amount),
                    }
                )
                if len(day_rows) >= per_day:
                    break
        parts.extend(day_rows)

    if not parts:
        raise ValueError(f"no trades sampled for {sym} / {split}")

    out = pd.DataFrame(parts).sort_values("timestamp").head(target).reset_index(drop=True)
    print(
        f"    trades {sym}: {len(out):,} rows from {len(days)} days "
        f"({out['timestamp'].min()} … {out['timestamp'].max()})",
        flush=True,
    )
    return out


def load_bbo_for_trades(sym: str, trades: pd.DataFrame, pad_s: int = 400) -> pd.DataFrame:
    """Load 1 s BBO bars only for calendar days present in the trade sample."""
    path = DATA / "binance_booktickers" / f"perp_{sym}.parquet"
    pf = pq.ParquetFile(path)
    cols = ["timestamp", "bid_price", "bid_amount", "ask_price", "ask_amount"]

    day_secs = (trades["timestamp"] // US_PER_S // 86400).unique()
    parts = []
    for day in sorted(day_secs):
        tmin = int(day * 86400 * US_PER_S - pad_s * US_PER_S)
        tmax = int((day + 1) * 86400 * US_PER_S + pad_s * US_PER_S)
        for rg_i in _eligible_row_groups(pf, tmin, tmax):
            df = pf.read_row_group(rg_i, columns=cols).to_pandas()
            mask = (df["timestamp"] >= tmin) & (df["timestamp"] <= tmax)
            if mask.any():
                parts.append(df.loc[mask])

    if not parts:
        raise ValueError(f"no BBO rows for {sym}")
    bbo = pd.concat(parts, ignore_index=True).sort_values("timestamp")
    bbo["sec"] = bbo["timestamp"] // US_PER_S
    bbo = bbo.groupby("sec", as_index=False).last()
    bbo["timestamp"] = bbo["sec"] * US_PER_S + US_PER_S - 1

    mid = (bbo["bid_price"] + bbo["ask_price"]) / 2
    denom = bbo["bid_amount"] + bbo["ask_amount"]
    bbo = bbo.assign(
        mid=mid,
        spread_bps=(bbo["ask_price"] - bbo["bid_price"]) / mid * 1e4,
        imbalance=(bbo["bid_amount"] - bbo["ask_amount"]) / denom.replace(0, np.nan),
        microprice=(bbo["bid_price"] * bbo["ask_amount"] + bbo["ask_price"] * bbo["bid_amount"])
        / denom.replace(0, np.nan),
    )
    bbo["microprice_dev_bps"] = (bbo["microprice"] - bbo["mid"]) / bbo["mid"] * 1e4
    print(f"    bbo {sym}: {len(bbo):,} rows (1s bars, {len(day_secs)} days)", flush=True)
    return bbo.reset_index(drop=True)


def _asof_lookup(bbo_ts: np.ndarray, bbo_vals: np.ndarray, query_ts: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(bbo_ts, query_ts, side="right") - 1
    out = np.full(len(query_ts), np.nan, dtype=np.float64)
    valid = idx >= 0
    out[valid] = bbo_vals[idx[valid]]
    return out


def add_flow_features(trades: pd.DataFrame, windows_s: tuple[int, ...] = (10, 30)) -> pd.DataFrame:
    out = trades.sort_values("timestamp").reset_index(drop=True)
    ts = out["timestamp"].to_numpy()
    sn = (out["side_sign"] * out["notional"]).to_numpy()
    abs_n = out["notional"].to_numpy()
    cum_sn = np.concatenate([[0.0], np.cumsum(sn)])
    cum_abs = np.concatenate([[0.0], np.cumsum(abs_n)])
    idx = np.arange(len(out))

    for w in windows_s:
        left = np.searchsorted(ts, ts - w * US_PER_S, side="left")
        flow = cum_sn[idx + 1] - cum_sn[left]
        vol = cum_abs[idx + 1] - cum_abs[left]
        out[f"flow_imb_{w}s"] = np.where(vol > 0, flow / vol, 0.0)
        out[f"flow_count_{w}s"] = (idx + 1 - left).astype(np.float32)
    return out


def attach_bbo_features(trades: pd.DataFrame, bbo: pd.DataFrame) -> pd.DataFrame:
    bbo_ts = bbo["timestamp"].to_numpy()
    bbo_mid = bbo["mid"].to_numpy()
    q = trades["timestamp"].to_numpy()

    out = trades.copy()
    for col, src in (
        ("mid", bbo_mid),
        ("spread_bps", bbo["spread_bps"].to_numpy()),
        ("imbalance", bbo["imbalance"].to_numpy()),
        ("microprice_dev_bps", bbo["microprice_dev_bps"].to_numpy()),
    ):
        out[col] = _asof_lookup(bbo_ts, src, q)

    for lag_s in (10, 30):
        mid_lag = _asof_lookup(bbo_ts, bbo_mid, q - lag_s * US_PER_S)
        out[f"mid_ret_{lag_s}s_bps"] = (out["mid"] - mid_lag) / out["mid"] * 1e4

    out["trade_edge_bps"] = out["side_sign"] * (out["price"] - out["mid"]) / out["price"] * 1e4
    out["imbalance_rel"] = out["side_sign"] * out["imbalance"]
    out["microprice_dev_rel"] = out["side_sign"] * out["microprice_dev_bps"]
    return out


def add_markout(trades: pd.DataFrame, bbo: pd.DataFrame, tau_s: int = 120) -> pd.DataFrame:
    bbo_ts = bbo["timestamp"].to_numpy()
    bbo_mid = bbo["mid"].to_numpy()
    bbo_max = bbo_ts[-1]

    out = trades.copy()
    tgt = out["timestamp"].to_numpy() + tau_s * US_PER_S
    valid = (tgt <= bbo_max) & out["mid"].notna().to_numpy()
    idx = np.searchsorted(bbo_ts, tgt, side="right") - 1
    idx = np.clip(idx, 0, len(bbo_ts) - 1)

    pnl = np.full(len(out), np.nan, dtype=np.float64)
    p = out["price"].to_numpy()
    s = out["side_sign"].to_numpy()
    pnl[valid] = -s[valid] * (bbo_mid[idx[valid]] - p[valid]) / p[valid] * 1e4 + REBATE_BPS
    out[f"markout_{tau_s}s"] = pnl
    out[f"edge_{tau_s}s"] = ~valid
    return out


def prepare_trades(trades: pd.DataFrame, sym: str) -> pd.DataFrame:
    out = trades.copy()
    out["notional"] = out["price"] * out["amount"]
    out["weight"] = out["notional"].clip(upper=W_CAP)
    out["side_sign"] = np.where(out["side"] == "buy", 1, -1).astype(np.int8)
    out["log_notional"] = np.log1p(out["notional"])
    out["hour_utc"] = ts_to_dt(out["timestamp"]).dt.hour.astype(np.int8)
    out["symbol"] = sym
    return out


def feature_cols(pooled: bool = False) -> list[str]:
    return BASE_FEATURE_COLS + (["is_btc"] if pooled else [])


def build_symbol_dataset(
    sym: str,
    split: str,
    n: int,
    tau_s: int = 120,
    seed: int = 42,
    n_days: int = 14,
) -> pd.DataFrame:
    trades = sample_trades_uniform(sym, split, target=n, n_days=n_days, seed=seed)
    trades = prepare_trades(trades, sym)
    trades = add_flow_features(trades)
    bbo = load_bbo_for_trades(sym, trades, pad_s=tau_s + 60)
    trades = attach_bbo_features(trades, bbo)
    trades = add_markout(trades, bbo, tau_s=tau_s)
    del bbo
    cols = feature_cols(pooled=False)
    target = f"markout_{tau_s}s"
    ok = trades[target].notna() & trades[cols].notna().all(axis=1)
    return trades.loc[ok].reset_index(drop=True)


def build_dataset(
    symbols: tuple[str, ...],
    split: str,
    n_per_symbol: int,
    tau_s: int = 120,
    seed: int = 42,
    n_days: int = 14,
) -> pd.DataFrame:
    frames = []
    for i, sym in enumerate(symbols):
        print(f"  [{split}] {sym}", flush=True)
        df = build_symbol_dataset(
            sym, split, n_per_symbol, tau_s=tau_s, seed=seed + i, n_days=n_days
        )
        if len(symbols) > 1:
            df = df.copy()
            df["is_btc"] = np.int8(1 if sym == "btcusdt" else 0)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def hour_symbol_demean(
    train_df: pd.DataFrame,
    df: pd.DataFrame,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats = (
        train_df.groupby(["symbol", "hour_utc"], observed=True)[target_col]
        .apply(lambda s: np.average(s, weights=train_df.loc[s.index, "weight"]))
        .reset_index(name="mu")
    )
    global_mean = float(np.average(train_df[target_col], weights=train_df["weight"]))

    def demean(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.merge(stats, on=["symbol", "hour_utc"], how="left")
        out["mu"] = out["mu"].fillna(global_mean)
        out[f"{target_col}_demean"] = out[target_col] - out["mu"]
        return out.drop(columns=["mu"])

    return demean(train_df), demean(df)


def weighted_rmse(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(np.average((y_true - y_pred) ** 2, weights=w)))


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.average(x, weights=w))


def eval_predictions(y: np.ndarray, pred: np.ndarray, w: np.ndarray, label: str = "") -> dict:
    base = weighted_mean(y, w)
    return {
        "split": label,
        "n": len(y),
        "baseline_wm_bps": base,
        "wrmse_model": weighted_rmse(y, pred, w),
        "wrmse_baseline": weighted_rmse(y, np.full_like(y, base), w),
        "corr": float(np.corrcoef(pred, y)[0, 1]) if len(y) > 1 else np.nan,
    }


def decile_spread(y: np.ndarray, pred: np.ndarray, w: np.ndarray, n: int = 10) -> float:
    q = pd.qcut(pred, n, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "w": w, "q": q})
    low = d[d["q"] == d["q"].min()]
    high = d[d["q"] == d["q"].max()]
    return weighted_mean(high["y"].to_numpy(), high["w"].to_numpy()) - weighted_mean(
        low["y"].to_numpy(), low["w"].to_numpy()
    )


def clip_target(df: pd.DataFrame, col: str, clip_bps: float = MARKOUT_CLIP_BPS) -> pd.DataFrame:
    out = df.copy()
    out["y"] = out[col].clip(-clip_bps, clip_bps)
    return out


def temporal_train_eval_split(
    df: pd.DataFrame,
    eval_frac: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the last eval_frac of timestamps from train for early stopping."""
    cut = df["timestamp"].quantile(1.0 - eval_frac)
    return df[df["timestamp"] < cut].copy(), df[df["timestamp"] >= cut].copy()


def train_markout_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    params: dict | None = None,
    use_demean: bool = False,
    per_symbol: bool = False,
    clip_bps: float = MARKOUT_CLIP_BPS,
) -> tuple[dict, pd.DataFrame]:
    """
    Train model(s). Returns ({symbol or 'pooled': model}, metrics DataFrame).
    Uses temporal split inside train for early stopping; val_df is true OOS.
    """
    params = params or DEFAULT_LGBM_PARAMS
    metrics = []

    def _fit(tr: pd.DataFrame, va: pd.DataFrame, label: str, fcols: list[str]) -> lgb.LGBMRegressor:
        import lightgbm as lgb

        ycol = target_col
        if use_demean:
            tr, va = hour_symbol_demean(tr, va, target_col)
            ycol = f"{target_col}_demean"
        tr, va = clip_target(tr, ycol, clip_bps), clip_target(va, ycol, clip_bps)
        tr_in, tr_es = temporal_train_eval_split(tr)

        m = lgb.LGBMRegressor(**params)
        m.fit(
            tr_in[fcols],
            tr_in["y"],
            sample_weight=tr_in["weight"],
            eval_set=[(tr_es[fcols], tr_es["y"])],
            eval_sample_weight=[tr_es["weight"]],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        pred = m.predict(va[fcols], num_iteration=m.best_iteration_)
        ev = eval_predictions(va["y"].to_numpy(), pred, va["weight"].to_numpy(), label)
        ev["model"] = label
        ev["best_iter"] = m.best_iteration_
        ev["decile_spread_bps"] = decile_spread(va["y"].to_numpy(), pred, va["weight"].to_numpy())
        ev["gain_pct"] = 100 * (1 - ev["wrmse_model"] / ev["wrmse_baseline"])
        metrics.append(ev)
        return m

    models: dict = {}
    if per_symbol:
        fcols = [c for c in feature_cols if c != "is_btc"]
        for sym in train_df["symbol"].unique():
            models[sym] = _fit(
                train_df[train_df["symbol"] == sym],
                val_df[val_df["symbol"] == sym],
                sym,
                fcols,
            )
    else:
        models["pooled"] = _fit(train_df, val_df, "pooled", feature_cols)

    return models, pd.DataFrame(metrics)


def relevance_from_markout(y: np.ndarray, n_bins: int = RANK_N_RELEVANCE_BINS) -> np.ndarray:
    """Integer relevance grades 0 … n_bins−1 for LambdaRank (required by LightGBM)."""
    return pd.qcut(y, n_bins, labels=False, duplicates="drop").astype(np.int32)


def add_rank_groups(
    df: pd.DataFrame,
    bucket_s: int = RANK_GROUP_BUCKET_S,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Sort rows by ranking query and return group sizes.

    Query = (symbol, floor timestamp to bucket_s). Trades within the same
    5-minute symbol window form one list to rank by markout.
    """
    out = df.copy()
    bucket_us = bucket_s * US_PER_S
    out["_rank_bucket"] = out["timestamp"] // bucket_us
    out["_rank_group"] = out.groupby(["symbol", "_rank_bucket"], observed=True).ngroup()
    out = out.sort_values("_rank_group").reset_index(drop=True)
    group_sizes = out.groupby("_rank_group", observed=True).size().to_numpy()
    return out.drop(columns=["_rank_bucket"]), group_sizes


def prepare_lambdarank_frame(
    df: pd.DataFrame,
    label_col: str,
    n_bins: int = RANK_N_RELEVANCE_BINS,
) -> pd.DataFrame:
    """Clip label and map to integer relevance grades."""
    out = clip_target(df, label_col)
    out["relevance"] = relevance_from_markout(out["y"].to_numpy(), n_bins=n_bins)
    return out


def train_lambdarank_markout(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    params: dict | None = None,
    bucket_s: int = RANK_GROUP_BUCKET_S,
    n_bins: int = RANK_N_RELEVANCE_BINS,
) -> tuple["lgb.LGBMRanker", pd.DataFrame, np.ndarray]:
    """
    Train LightGBM LambdaRank via LGBMRanker (native ranking API).

    Early stopping on temporal hold-out inside train. Returns (model, val metrics row, val predictions).
    """
    import lightgbm as lgb
    from lightgbm import LGBMRanker

    params = params or DEFAULT_LAMBDARANK_PARAMS
    rank_params = {k: v for k, v in params.items() if k != "ndcg_eval_at"}

    tr = prepare_lambdarank_frame(train_df, target_col, n_bins=n_bins)
    tr_in, tr_es = temporal_train_eval_split(tr)
    tr_in, g_in = add_rank_groups(tr_in, bucket_s=bucket_s)
    tr_es, g_es = add_rank_groups(tr_es, bucket_s=bucket_s)
    va = prepare_lambdarank_frame(val_df, target_col, n_bins=n_bins)
    va, g_va = add_rank_groups(va, bucket_s=bucket_s)

    ranker = LGBMRanker(**rank_params)
    fit_kwargs = dict(
        eval_set=[(tr_es[feature_cols], tr_es["relevance"])],
        eval_group=[g_es],
        eval_sample_weight=[tr_es["weight"]],
        eval_metric="ndcg",
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    if "ndcg_eval_at" in params:
        fit_kwargs["eval_at"] = params["ndcg_eval_at"]

    ranker.fit(
        tr_in[feature_cols],
        tr_in["relevance"],
        group=g_in,
        sample_weight=tr_in["weight"],
        **fit_kwargs,
    )

    pred = ranker.predict(tr_es[feature_cols], num_iteration=ranker.best_iteration_)
    pred_val = ranker.predict(va[feature_cols], num_iteration=ranker.best_iteration_)

    rows = []
    for label, df, p in [
        ("train_es", tr_es, pred),
        ("validation", va, pred_val),
    ]:
        y, w = df["y"].to_numpy(), df["weight"].to_numpy()
        ev = eval_predictions(y, p, w, label)
        ev["objective"] = "lambdarank"
        ev["best_iter"] = ranker.best_iteration_
        ev["decile_spread_bps"] = decile_spread(y, p, w)
        ev["gain_pct"] = 100 * (1 - ev["wrmse_model"] / ev["wrmse_baseline"])
        if label == "train_es" and ranker.best_score_:
            ev["ndcg@10"] = float(ranker.best_score_.get("valid_0", {}).get("ndcg@10", np.nan))
        rows.append(ev)

    return ranker, pd.DataFrame(rows), pred_val

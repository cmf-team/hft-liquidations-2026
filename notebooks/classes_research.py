from __future__ import annotations

import gc
from datetime import datetime
from typing import Iterable

import numpy as np
import polars as pl

from baseline_filters import OppositeLiquidationFilter
from markout_score import HORIZONS_SEC, iter_time_chunks, markout_frame, normalize_lazy


def _add_bbo_features(
    markouts: pl.DataFrame,
    bbo: pl.DataFrame | pl.LazyFrame,
    spread_quantile: float = 0.95,
) -> pl.DataFrame:
    min_ts = int(markouts["timestamp"].min())
    max_ts = int(markouts["timestamp"].max())

    bbo_features = (
        normalize_lazy(bbo)
        .filter(pl.col("timestamp").is_between(min_ts, max_ts, closed="both"))
        .with_columns(
            ((pl.col("ask_price") + pl.col("bid_price")) / 2).alias("mid"),
            ((pl.col("ask_price") - pl.col("bid_price")) / ((pl.col("ask_price") + pl.col("bid_price")) / 2) * 10_000).alias("spread_bps"),
        )
        .select("timestamp", "mid", "spread_bps")
        .sort("timestamp")
        .collect()
    )

    if bbo_features.height == 0:
        return markouts.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("spread_bps"),
            pl.lit(False).alias("class_high_spread"),
            pl.lit(None, dtype=pl.Float64).alias("distance_to_mid_bps"),
            pl.lit(False).alias("class_far_from_mid"),
        )

    spread_threshold = bbo_features["spread_bps"].quantile(spread_quantile)
    distance_threshold = 1.0

    result = (
        markouts.lazy()
        .sort("timestamp")
        .join_asof(
            bbo_features.lazy(),
            on="timestamp",
            strategy="backward",
        )
        .with_columns(
            (pl.col("spread_bps") >= spread_threshold).alias("class_high_spread"),
            ((pl.col("price") - pl.col("mid")).abs() / pl.col("mid") * 10_000).alias(
                "distance_to_mid_bps"
            ),
        )
        .with_columns(
            (pl.col("distance_to_mid_bps") >= distance_threshold).alias("class_far_from_mid")
        )
        .collect()
    )
    del bbo_features
    gc.collect()
    return result


def _add_session_class(markouts: pl.DataFrame) -> pl.DataFrame:
    return markouts.with_columns(
        pl.from_epoch("timestamp", time_unit="us").dt.hour().alias("hour")
    ).with_columns(
        pl.when(pl.col("hour").is_between(0, 7))
        .then(pl.lit("asia"))
        .when(pl.col("hour").is_between(8, 15))
        .then(pl.lit("europe"))
        .otherwise(pl.lit("america"))
        .alias("class_session")
    )


def build_class_markouts(
    trades: pl.DataFrame | pl.LazyFrame,
    bbo: pl.DataFrame | pl.LazyFrame,
    liq_binance: pl.DataFrame | pl.LazyFrame,
    start: str | datetime | int,
    end: str | datetime | int,
    horizons_sec: Iterable[int] = HORIZONS_SEC,
    spread_quantile: float = 0.95,
    liq_window_sec: int = 300,
    liq_threshold_usd: float = 100_000,
) -> pl.DataFrame:
    frames = []
    liq_model = OppositeLiquidationFilter(
        "binance",
        window_sec=liq_window_sec,
        threshold_usd=liq_threshold_usd,
    )

    for horizon_sec in horizons_sec:
        markouts = markout_frame(trades, bbo, horizon_sec, start=start, end=end).collect()
        if markouts.height == 0:
            continue
        markouts = _add_bbo_features(markouts, bbo, spread_quantile=spread_quantile)
        markouts = _add_session_class(markouts)
        markouts = markouts.with_columns(
            pl.Series(
                "class_opposite_liq",
                liq_model.predict(markouts, liq_binance, liq_binance),
            ).cast(pl.Boolean)
        )
        frames.append(markouts)
        del markouts
        gc.collect()

    if not frames:
        return pl.DataFrame()
    result = pl.concat(frames)
    del frames
    gc.collect()
    return result


def summarize_binary_class(markouts: pl.DataFrame, class_col: str) -> pl.DataFrame:
    if markouts.is_empty():
        return pl.DataFrame()

    grouped = (
        markouts.group_by("horizon_sec", class_col)
        .agg(
            pl.len().alias("n_trades"),
            pl.col("w").sum().alias("turnover"),
            ((pl.col("w") * pl.col("pnl_bps")).sum() / pl.col("w").sum()).alias("pnl_bps"),
            pl.col("pnl_bps").median().alias("median_pnl_bps"),
        )
        .with_columns(pl.col(class_col).cast(pl.Utf8).alias("class_value"))
        .select("horizon_sec", "class_value", "n_trades", "turnover", "pnl_bps", "median_pnl_bps")
    )

    true_df = grouped.filter(pl.col("class_value") == "true").rename(
        {
            "n_trades": "n_class",
            "turnover": "turnover_class",
            "pnl_bps": "pnl_class_bps",
            "median_pnl_bps": "median_pnl_class_bps",
        }
    )
    false_df = grouped.filter(pl.col("class_value") == "false").rename(
        {
            "n_trades": "n_other",
            "turnover": "turnover_other",
            "pnl_bps": "pnl_other_bps",
            "median_pnl_bps": "median_pnl_other_bps",
        }
    )

    return (
        true_df.join(false_df, on="horizon_sec", how="inner")
        .with_columns(
            pl.lit(class_col).alias("class_name"),
            (pl.col("pnl_class_bps") - pl.col("pnl_other_bps")).alias("pnl_diff_bps"),
            (
                pl.col("turnover_class")
                / (pl.col("turnover_class") + pl.col("turnover_other"))
            ).alias("turnover_share"),
        )
        .select(
            "class_name",
            "horizon_sec",
            "n_class",
            "turnover_share",
            "pnl_class_bps",
            "pnl_other_bps",
            "pnl_diff_bps",
            "median_pnl_class_bps",
            "median_pnl_other_bps",
        )
        .sort("class_name", "horizon_sec")
    )


def summarize_session_class(markouts: pl.DataFrame) -> pl.DataFrame:
    if markouts.is_empty():
        return pl.DataFrame()

    return (
        markouts.group_by("horizon_sec", "class_session")
        .agg(
            pl.len().alias("n_trades"),
            pl.col("w").sum().alias("turnover"),
            ((pl.col("w") * pl.col("pnl_bps")).sum() / pl.col("w").sum()).alias("pnl_bps"),
            pl.col("pnl_bps").median().alias("median_pnl_bps"),
        )
        .with_columns(
            (pl.col("turnover") / pl.sum("turnover").over("horizon_sec")).alias("turnover_share")
        )
        .sort("horizon_sec", "class_session")
    )


def summarize_classes(markouts: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    binary = pl.concat(
        [
            summarize_binary_class(markouts, "class_high_spread"),
            summarize_binary_class(markouts, "class_far_from_mid"),
            summarize_binary_class(markouts, "class_opposite_liq"),
        ],
        how="vertical",
    )
    sessions = summarize_session_class(markouts)
    return binary, sessions


def _binary_totals(markouts: pl.DataFrame, class_col: str) -> pl.DataFrame:
    return (
        markouts.group_by("horizon_sec", class_col)
        .agg(
            pl.len().alias("n_trades"),
            pl.col("w").sum().alias("turnover"),
            (pl.col("w") * pl.col("pnl_bps")).sum().alias("pnl_num"),
        )
        .with_columns(
            pl.lit(class_col).alias("class_name"),
            pl.col(class_col).cast(pl.Utf8).alias("class_value"),
        )
        .select("class_name", "horizon_sec", "class_value", "n_trades", "turnover", "pnl_num")
    )


def _session_totals(markouts: pl.DataFrame) -> pl.DataFrame:
    return (
        markouts.group_by("horizon_sec", "class_session")
        .agg(
            pl.len().alias("n_trades"),
            pl.col("w").sum().alias("turnover"),
            (pl.col("w") * pl.col("pnl_bps")).sum().alias("pnl_num"),
        )
        .select("horizon_sec", "class_session", "n_trades", "turnover", "pnl_num")
    )


def _finalize_binary_totals(totals: pl.DataFrame) -> pl.DataFrame:
    grouped = (
        totals.group_by("class_name", "horizon_sec", "class_value")
        .agg(
            pl.col("n_trades").sum(),
            pl.col("turnover").sum(),
            pl.col("pnl_num").sum(),
        )
        .with_columns((pl.col("pnl_num") / pl.col("turnover")).alias("pnl_bps"))
    )
    true_df = grouped.filter(pl.col("class_value") == "true").rename(
        {"n_trades": "n_class", "turnover": "turnover_class", "pnl_bps": "pnl_class_bps"}
    )
    false_df = grouped.filter(pl.col("class_value") == "false").rename(
        {"n_trades": "n_other", "turnover": "turnover_other", "pnl_bps": "pnl_other_bps"}
    )
    return (
        true_df.join(false_df, on=["class_name", "horizon_sec"], how="inner")
        .with_columns(
            (pl.col("pnl_class_bps") - pl.col("pnl_other_bps")).alias("pnl_diff_bps"),
            (
                pl.col("turnover_class")
                / (pl.col("turnover_class") + pl.col("turnover_other"))
            ).alias("turnover_share"),
        )
        .select(
            "class_name",
            "horizon_sec",
            "n_class",
            "turnover_share",
            "pnl_class_bps",
            "pnl_other_bps",
            "pnl_diff_bps",
        )
        .sort("class_name", "horizon_sec")
    )


def _finalize_session_totals(totals: pl.DataFrame) -> pl.DataFrame:
    return (
        totals.group_by("horizon_sec", "class_session")
        .agg(
            pl.col("n_trades").sum(),
            pl.col("turnover").sum(),
            pl.col("pnl_num").sum(),
        )
        .with_columns(
            (pl.col("pnl_num") / pl.col("turnover")).alias("pnl_bps"),
            (pl.col("turnover") / pl.sum("turnover").over("horizon_sec")).alias("turnover_share"),
        )
        .select("horizon_sec", "class_session", "n_trades", "turnover", "pnl_bps", "turnover_share")
        .sort("horizon_sec", "class_session")
    )


def summarize_classes_streaming(
    trades: pl.DataFrame | pl.LazyFrame,
    bbo: pl.DataFrame | pl.LazyFrame,
    liq_binance: pl.DataFrame | pl.LazyFrame,
    start: str | datetime | int,
    end: str | datetime | int,
    horizons_sec: Iterable[int] = HORIZONS_SEC,
    spread_quantile: float = 0.95,
    liq_window_sec: int = 300,
    liq_threshold_usd: float = 100_000,
    chunk_days: float = 1.0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    binary_totals = []
    session_totals = []
    liq_model = OppositeLiquidationFilter(
        "binance",
        window_sec=liq_window_sec,
        threshold_usd=liq_threshold_usd,
    )

    for chunk_start, chunk_end in iter_time_chunks(start, end, chunk_days):
        print(f"classes chunk {chunk_start} -> {chunk_end}", flush=True)
        for horizon_sec in horizons_sec:
            markouts = markout_frame(trades, bbo, horizon_sec, start=chunk_start, end=chunk_end).collect()
            if markouts.height == 0:
                del markouts
                gc.collect()
                continue
            markouts = _add_bbo_features(markouts, bbo, spread_quantile=spread_quantile)
            markouts = _add_session_class(markouts)
            markouts = markouts.with_columns(
                pl.Series(
                    "class_opposite_liq",
                    liq_model.predict(markouts, liq_binance, liq_binance),
                ).cast(pl.Boolean)
            )

            binary_totals.extend(
                [
                    _binary_totals(markouts, "class_high_spread"),
                    _binary_totals(markouts, "class_far_from_mid"),
                    _binary_totals(markouts, "class_opposite_liq"),
                ]
            )
            session_totals.append(_session_totals(markouts))
            del markouts
            gc.collect()

    if not binary_totals:
        return pl.DataFrame(), pl.DataFrame()
    binary = _finalize_binary_totals(pl.concat(binary_totals))
    sessions = _finalize_session_totals(pl.concat(session_totals))
    del binary_totals, session_totals
    gc.collect()
    return binary, sessions

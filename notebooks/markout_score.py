from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

import gc
import polars as pl


HORIZONS_SEC = (30, 120, 300)
TURNOVER_FLOOR_PER_DAY = 500_000.0
US_IN_SECOND = 1_000_000


def to_timestamp_us(value: str | datetime | int | None) -> int | None:
    if value is None or isinstance(value, int):
        return value

    if isinstance(value, str):
        value = datetime.fromisoformat(value)

    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)

    return int(value.timestamp() * US_IN_SECOND)


def normalize_lazy(frame: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    return frame.lazy() if isinstance(frame, pl.DataFrame) else frame


def apply_time_range(
    frame: pl.DataFrame | pl.LazyFrame,
    start: str | datetime | int | None = None,
    end: str | datetime | int | None = None,
) -> pl.LazyFrame:
    lf = normalize_lazy(frame)
    start_us = to_timestamp_us(start)
    end_us = to_timestamp_us(end)

    if start_us is not None:
        lf = lf.filter(pl.col("timestamp") >= start_us)
    if end_us is not None:
        lf = lf.filter(pl.col("timestamp") < end_us)
    return lf


def iter_time_chunks(start: str | datetime | int, end: str | datetime | int, chunk_days: float):
    start_us = to_timestamp_us(start)
    end_us = to_timestamp_us(end)
    chunk_us = int(chunk_days * 86_400 * US_IN_SECOND)

    if start_us is None or end_us is None:
        raise ValueError("start and end are required for chunked scoring")
    if chunk_us <= 0:
        raise ValueError("chunk_days must be positive")

    chunk_start = start_us
    while chunk_start < end_us:
        chunk_end = min(chunk_start + chunk_us, end_us)
        yield chunk_start, chunk_end
        chunk_start = chunk_end

def markout_frame(
    trades: pl.DataFrame | pl.LazyFrame,
    bbo: pl.DataFrame | pl.LazyFrame,
    horizon_sec: int,
    start: str | datetime | int | None = None,
    end: str | datetime | int | None = None,
) -> pl.LazyFrame:
    """Return one row per trade with exact markout inputs for a horizon.

    `mid_future` is the last observed Binance BBO mid at `trade_timestamp + horizon`.
    Trades whose horizon is outside the available BBO range are removed by the join.
    """

    horizon_us = horizon_sec * US_IN_SECOND

    trades_lf = (
        apply_time_range(trades, start=start, end=end)
        .with_row_index("trade_idx")
        .with_columns(
            (pl.col("price") * pl.col("amount")).clip(upper_bound=100_000).alias("w"),
            pl.when(pl.col("side") == "buy").then(1).otherwise(-1).alias("s"),
            (pl.col("timestamp") + horizon_us).alias("target_timestamp"),
        )
        .select("trade_idx", "timestamp", "target_timestamp", "side", "price", "amount", "w", "s")
        .sort("target_timestamp")
    )

    bbo_lf = (
        normalize_lazy(bbo)
        .with_columns(((pl.col("bid_price") + pl.col("ask_price")) / 2).alias("mid_future"))
        .select(pl.col("timestamp").alias("bbo_timestamp"), "mid_future")
        .sort("bbo_timestamp")
    )

    return (
        trades_lf.join_asof(
            bbo_lf,
            left_on="target_timestamp",
            right_on="bbo_timestamp",
            strategy="backward",
        )
        .filter(pl.col("mid_future").is_not_null())
        .with_columns(
            (
                -pl.col("s") * (pl.col("mid_future") - pl.col("price")) / pl.col("price") * 10_000
                + 0.5
            ).alias("pnl_bps"),
            pl.lit(horizon_sec).alias("horizon_sec"),
        )
        .sort("trade_idx")
    )

def score_markouts(
    markouts: pl.DataFrame | pl.LazyFrame,
    filter_col: str = "filter",
    number_of_days: float | None = None,
) -> pl.DataFrame:
    totals = score_totals(markouts, filter_col=filter_col)
    result = finalize_score_totals(totals, number_of_days=number_of_days)
    del totals
    gc.collect()
    return result

def score_totals(
    markouts: pl.DataFrame | pl.LazyFrame,
    filter_col: str = "filter",
) -> pl.DataFrame:
    lf = normalize_lazy(markouts).with_columns(pl.col(filter_col).cast(pl.Int8).alias(filter_col))
    result = lf.select(_score_total_exprs(filter_col)).collect()
    del lf
    gc.collect()
    return result


def _score_total_exprs(filter_col: str, prefix: str = "") -> list[pl.Expr]:
    positive_pnl = pl.max_horizontal(pl.col("pnl_bps"), pl.lit(0.0))
    negative_pnl_abs = pl.max_horizontal(-pl.col("pnl_bps"), pl.lit(0.0))
    kept = 1 - pl.col(filter_col)
    filtered = pl.col(filter_col)

    def name(metric: str) -> str:
        return f"{prefix}{metric}"

    return [
        (pl.col("w") * pl.col("pnl_bps")).sum().alias(name("all_pnl_num")),
        pl.col("w").sum().alias(name("all_turnover")),
        (kept * pl.col("w") * pl.col("pnl_bps")).sum().alias(name("kept_pnl_num")),
        (kept * pl.col("w")).sum().alias(name("kept_turnover")),
        (filtered * pl.col("w") * pl.col("pnl_bps")).sum().alias(name("filtered_pnl_num")),
        (filtered * pl.col("w")).sum().alias(name("filtered_turnover")),
        (pl.col("w") * negative_pnl_abs).sum().alias(name("all_bad_pnl_abs")),
        (filtered * pl.col("w") * negative_pnl_abs).sum().alias(name("filtered_bad_pnl_abs")),
        (pl.col("w") * positive_pnl).sum().alias(name("all_good_pnl")),
        (filtered * pl.col("w") * positive_pnl).sum().alias(name("filtered_good_pnl")),
        (pl.col("w") * (pl.col("pnl_bps") > 0).cast(pl.Int8)).sum().alias(
            name("all_win_turnover")
        ),
        (kept * pl.col("w") * (pl.col("pnl_bps") > 0).cast(pl.Int8)).sum().alias(
            name("kept_win_turnover")
        ),
        (filtered * pl.col("w") * (pl.col("pnl_bps") > 0).cast(pl.Int8)).sum().alias(
            name("filtered_win_turnover")
        ),
        (pl.col("w") * positive_pnl).sum().alias(name("all_win_pnl_num")),
        (pl.col("w") * (pl.col("pnl_bps") > 0).cast(pl.Int8)).sum().alias(
            name("all_win_pnl_den")
        ),
        (pl.col("w") * pl.min_horizontal(pl.col("pnl_bps"), pl.lit(0.0))).sum().alias(
            name("all_loss_pnl_num")
        ),
        (pl.col("w") * (pl.col("pnl_bps") < 0).cast(pl.Int8)).sum().alias(
            name("all_loss_pnl_den")
        ),
        (kept * pl.col("w") * positive_pnl).sum().alias(name("kept_win_pnl_num")),
        (kept * pl.col("w") * (pl.col("pnl_bps") > 0).cast(pl.Int8)).sum().alias(
            name("kept_win_pnl_den")
        ),
        (kept * pl.col("w") * pl.min_horizontal(pl.col("pnl_bps"), pl.lit(0.0))).sum().alias(
            name("kept_loss_pnl_num")
        ),
        (kept * pl.col("w") * (pl.col("pnl_bps") < 0).cast(pl.Int8)).sum().alias(
            name("kept_loss_pnl_den")
        ),
        (filtered * pl.col("w") * positive_pnl).sum().alias(name("filtered_win_pnl_num")),
        (filtered * pl.col("w") * (pl.col("pnl_bps") > 0).cast(pl.Int8)).sum().alias(
            name("filtered_win_pnl_den")
        ),
        (filtered * pl.col("w") * pl.min_horizontal(pl.col("pnl_bps"), pl.lit(0.0))).sum().alias(
            name("filtered_loss_pnl_num")
        ),
        (filtered * pl.col("w") * (pl.col("pnl_bps") < 0).cast(pl.Int8)).sum().alias(
            name("filtered_loss_pnl_den")
        ),
        pl.len().alias(name("n_trades")),
        pl.col("timestamp").min().alias(name("first_timestamp")),
        pl.col("timestamp").max().alias(name("last_timestamp")),
    ]


def score_totals_many(
    markouts: pl.DataFrame | pl.LazyFrame,
    filter_cols: Iterable[str],
) -> pl.DataFrame:
    filter_cols = list(filter_cols)
    lf = normalize_lazy(markouts).with_columns(
        [pl.col(filter_col).cast(pl.Int8).alias(filter_col) for filter_col in filter_cols]
    )

    exprs = []
    prefixes = {}
    for idx, filter_col in enumerate(filter_cols):
        prefix = f"f{idx}__"
        prefixes[filter_col] = prefix
        exprs.extend(_score_total_exprs(filter_col, prefix=prefix))

    wide = lf.select(exprs).collect()
    rows = []
    metric_names = [name.removeprefix(prefixes[filter_cols[0]]) for name in wide.columns if name.startswith(prefixes[filter_cols[0]])]
    for filter_col in filter_cols:
        prefix = prefixes[filter_col]
        rows.append(
            {
                "filter_col": filter_col,
                **{metric: wide[f"{prefix}{metric}"][0] for metric in metric_names},
            }
        )

    result = pl.DataFrame(rows)
    del lf, wide, rows
    gc.collect()
    return result


def finalize_score_totals(
    totals: pl.DataFrame | pl.LazyFrame,
    number_of_days: float | None = None,
    group_cols: Iterable[str] | None = None,
) -> pl.DataFrame:
    lf = normalize_lazy(totals)
    group_cols = list(group_cols or [])

    aggregations = [
        pl.col("all_pnl_num").sum().alias("all_pnl_num"),
        pl.col("all_turnover").sum().alias("all_turnover"),
        pl.col("kept_pnl_num").sum().alias("kept_pnl_num"),
        pl.col("kept_turnover").sum().alias("kept_turnover"),
        pl.col("filtered_pnl_num").sum().alias("filtered_pnl_num"),
        pl.col("filtered_turnover").sum().alias("filtered_turnover"),
        pl.col("all_bad_pnl_abs").sum().alias("all_bad_pnl_abs"),
        pl.col("filtered_bad_pnl_abs").sum().alias("filtered_bad_pnl_abs"),
        pl.col("all_good_pnl").sum().alias("all_good_pnl"),
        pl.col("filtered_good_pnl").sum().alias("filtered_good_pnl"),
        pl.col("all_win_turnover").sum().alias("all_win_turnover"),
        pl.col("kept_win_turnover").sum().alias("kept_win_turnover"),
        pl.col("filtered_win_turnover").sum().alias("filtered_win_turnover"),
        pl.col("all_win_pnl_num").sum().alias("all_win_pnl_num"),
        pl.col("all_win_pnl_den").sum().alias("all_win_pnl_den"),
        pl.col("all_loss_pnl_num").sum().alias("all_loss_pnl_num"),
        pl.col("all_loss_pnl_den").sum().alias("all_loss_pnl_den"),
        pl.col("kept_win_pnl_num").sum().alias("kept_win_pnl_num"),
        pl.col("kept_win_pnl_den").sum().alias("kept_win_pnl_den"),
        pl.col("kept_loss_pnl_num").sum().alias("kept_loss_pnl_num"),
        pl.col("kept_loss_pnl_den").sum().alias("kept_loss_pnl_den"),
        pl.col("filtered_win_pnl_num").sum().alias("filtered_win_pnl_num"),
        pl.col("filtered_win_pnl_den").sum().alias("filtered_win_pnl_den"),
        pl.col("filtered_loss_pnl_num").sum().alias("filtered_loss_pnl_num"),
        pl.col("filtered_loss_pnl_den").sum().alias("filtered_loss_pnl_den"),
        pl.col("n_trades").sum().alias("n_trades"),
        pl.col("first_timestamp").min().alias("first_timestamp"),
        pl.col("last_timestamp").max().alias("last_timestamp"),
    ]

    if group_cols:
        lf = lf.group_by(group_cols).agg(aggregations)
    else:
        lf = lf.select(aggregations)

    if number_of_days is None:
        day_count_expr = (
            (pl.col("last_timestamp") - pl.col("first_timestamp")) / (86_400 * US_IN_SECOND)
        ).alias("number_of_days")
    else:
        day_count_expr = pl.lit(float(number_of_days)).alias("number_of_days")

    result = (
        lf.with_columns(
            (pl.col("all_pnl_num") / pl.col("all_turnover")).alias("pnl_all_bps"),
            (pl.col("kept_pnl_num") / pl.col("kept_turnover")).alias("pnl_kept_bps"),
            (pl.col("filtered_pnl_num") / pl.col("filtered_turnover")).alias("pnl_filtered_bps"),
            (pl.col("kept_turnover") / day_count_expr).alias("kept_turnover_per_day"),
            day_count_expr,
        )
        .with_columns(
            (pl.col("pnl_kept_bps") - pl.col("pnl_all_bps")).alias("score_bps"),
            (pl.col("kept_turnover_per_day") >= TURNOVER_FLOOR_PER_DAY).alias(
                "turnover_constraint_ok"
            ),
            (pl.col("filtered_bad_pnl_abs") / pl.col("all_bad_pnl_abs")).alias(
                "bad_trade_capture"
            ),
            (pl.col("filtered_good_pnl") / pl.col("all_good_pnl")).alias(
                "good_trade_leakage"
            ),
            (pl.col("all_win_turnover") / pl.col("all_turnover")).alias("hit_rate_all"),
            (pl.col("kept_win_turnover") / pl.col("kept_turnover")).alias("hit_rate_kept"),
            (pl.col("filtered_win_turnover") / pl.col("filtered_turnover")).alias(
                "hit_rate_filtered"
            ),
            (pl.col("all_win_pnl_num") / pl.col("all_win_pnl_den")).alias(
                "avg_win_all_bps"
            ),
            (pl.col("all_loss_pnl_num") / pl.col("all_loss_pnl_den")).alias(
                "avg_loss_all_bps"
            ),
            (pl.col("kept_win_pnl_num") / pl.col("kept_win_pnl_den")).alias(
                "avg_win_kept_bps"
            ),
            (pl.col("kept_loss_pnl_num") / pl.col("kept_loss_pnl_den")).alias(
                "avg_loss_kept_bps"
            ),
            (pl.col("filtered_win_pnl_num") / pl.col("filtered_win_pnl_den")).alias(
                "avg_win_filtered_bps"
            ),
            (pl.col("filtered_loss_pnl_num") / pl.col("filtered_loss_pnl_den")).alias(
                "avg_loss_filtered_bps"
            ),
        )
        .collect()
    )
    gc.collect()
    return result

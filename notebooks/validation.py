from __future__ import annotations

import gc
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from statistics import NormalDist
from typing import Iterable

import numpy as np
import polars as pl

from baseline_filters import BaselineModel, NoneFilter, RandomFilter, evaluate_models_streaming
from markout_score import HORIZONS_SEC, to_timestamp_us


@dataclass(frozen=True)
class PurgedEmbargoedFold:
    fold_id: int
    test_start: str
    test_end: str
    purge_start: str
    embargo_end: str
    train_intervals: tuple[tuple[str, str], ...]


def _to_utc_datetime(value: str | datetime | int) -> datetime:
    if isinstance(value, int):
        return datetime.fromtimestamp(value / 1_000_000, tz=timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _fmt_date(value: datetime) -> str:
    return value.strftime("%Y-%m-%d")


def _fmt_timestamp(value: datetime) -> str:
    return value.replace(tzinfo=None).isoformat()


def iter_daily_splits(start: str | datetime | int, end: str | datetime | int):
    day_start = _to_utc_datetime(start)
    end_dt = _to_utc_datetime(end)
    while day_start < end_dt:
        day_end = min(day_start + timedelta(days=1), end_dt)
        yield _fmt_date(day_start), _fmt_timestamp(day_start), _fmt_timestamp(day_end)
        day_start = day_end


def iter_purged_embargoed_folds(
    start: str | datetime | int,
    end: str | datetime | int,
    test_days: int = 7,
    step_days: int | None = None,
    purge_sec: int = 300,
    embargo_sec: int = 300,
) -> list[PurgedEmbargoedFold]:
    """Build contiguous test folds and train intervals excluding purge/embargo.

    For a test interval [test_start, test_end), train is allowed in:
    [start, test_start - purge) and [test_end + embargo, end).
    """

    data_start = _to_utc_datetime(start)
    data_end = _to_utc_datetime(end)
    step_days = test_days if step_days is None else step_days
    folds = []

    fold_id = 0
    test_start = data_start
    while test_start < data_end:
        test_end = min(test_start + timedelta(days=test_days), data_end)
        purge_start = max(data_start, test_start - timedelta(seconds=purge_sec))
        embargo_end = min(data_end, test_end + timedelta(seconds=embargo_sec))

        train_intervals = []
        if data_start < purge_start:
            train_intervals.append((_fmt_timestamp(data_start), _fmt_timestamp(purge_start)))
        if embargo_end < data_end:
            train_intervals.append((_fmt_timestamp(embargo_end), _fmt_timestamp(data_end)))

        folds.append(
            PurgedEmbargoedFold(
                fold_id=fold_id,
                test_start=_fmt_timestamp(test_start),
                test_end=_fmt_timestamp(test_end),
                purge_start=_fmt_timestamp(purge_start),
                embargo_end=_fmt_timestamp(embargo_end),
                train_intervals=tuple(train_intervals),
            )
        )

        fold_id += 1
        test_start = test_start + timedelta(days=step_days)

    return folds


def purged_embargoed_fold_table(folds: Iterable[PurgedEmbargoedFold]) -> pl.DataFrame:
    rows = []
    for fold in folds:
        rows.append(
            {
                "fold_id": fold.fold_id,
                "test_start": fold.test_start,
                "test_end": fold.test_end,
                "purge_start": fold.purge_start,
                "embargo_end": fold.embargo_end,
                "train_intervals": repr(fold.train_intervals),
                "n_train_intervals": len(fold.train_intervals),
            }
        )
    return pl.DataFrame(rows)


def purged_embargoed_cv_validation(
    models: Iterable[BaselineModel],
    trades: pl.DataFrame | pl.LazyFrame,
    bbo: pl.DataFrame | pl.LazyFrame,
    liq_binance: pl.DataFrame | pl.LazyFrame,
    liq_bybit: pl.DataFrame | pl.LazyFrame,
    start: str | datetime | int,
    end: str | datetime | int,
    test_days: int = 7,
    step_days: int | None = None,
    purge_sec: int = 300,
    embargo_sec: int = 300,
    horizons_sec: Iterable[int] = HORIZONS_SEC,
    chunk_days: float = 1.0,
) -> pl.DataFrame:
    folds = iter_purged_embargoed_folds(
        start,
        end,
        test_days=test_days,
        step_days=step_days,
        purge_sec=purge_sec,
        embargo_sec=embargo_sec,
    )

    rows = []
    for fold in folds:
        number_of_days = (
            to_timestamp_us(fold.test_end) - to_timestamp_us(fold.test_start)
        ) / (86_400 * 1_000_000)

        result = evaluate_models_streaming(
            models,
            trades,
            bbo,
            liq_binance,
            liq_bybit,
            start=fold.test_start,
            end=fold.test_end,
            number_of_days=number_of_days,
            horizons_sec=horizons_sec,
            chunk_days=chunk_days,
        ).with_columns(
            pl.lit(fold.fold_id).alias("fold_id"),
            pl.lit(fold.test_start).alias("test_start"),
            pl.lit(fold.test_end).alias("test_end"),
            pl.lit(fold.purge_start).alias("purge_start"),
            pl.lit(fold.embargo_end).alias("embargo_end"),
        )
        rows.append(result)
        del result
        gc.collect()

    if not rows:
        return pl.DataFrame()

    result = pl.concat(rows).select(
        "fold_id",
        "test_start",
        "test_end",
        "purge_start",
        "embargo_end",
        "baseline",
        "horizon_sec",
        "score_bps",
        "pnl_all_bps",
        "pnl_kept_bps",
        "pnl_filtered_bps",
        "filtered_turnover_share",
        "kept_turnover_per_day",
        "turnover_constraint_ok",
        "n_trades",
    )
    del rows
    gc.collect()
    return result


def daily_model_validation(
    models: Iterable[BaselineModel],
    trades: pl.DataFrame | pl.LazyFrame,
    bbo: pl.DataFrame | pl.LazyFrame,
    liq_binance: pl.DataFrame | pl.LazyFrame,
    liq_bybit: pl.DataFrame | pl.LazyFrame,
    start: str | datetime | int,
    end: str | datetime | int,
    horizons_sec: Iterable[int] = HORIZONS_SEC,
    chunk_days: float = 1.0,
) -> pl.DataFrame:
    rows = []
    for date, day_start, day_end in iter_daily_splits(start, end):
        number_of_days = (to_timestamp_us(day_end) - to_timestamp_us(day_start)) / (86_400 * 1_000_000)
        result = evaluate_models_streaming(
            models,
            trades,
            bbo,
            liq_binance,
            liq_bybit,
            start=day_start,
            end=day_end,
            number_of_days=number_of_days,
            horizons_sec=horizons_sec,
            chunk_days=chunk_days,
        ).with_columns(pl.lit(date).alias("date"))
        rows.append(result)
        del result
        gc.collect()

    if not rows:
        return pl.DataFrame()

    result = pl.concat(rows).select(
        "date",
        "baseline",
        "horizon_sec",
        "score_bps",
        "pnl_all_bps",
        "pnl_kept_bps",
        "pnl_filtered_bps",
        "filtered_turnover_share",
        "kept_turnover_per_day",
        "turnover_constraint_ok",
        "n_trades",
    )
    del rows
    gc.collect()
    return result


def paired_daily_score_diff(
    daily_scores: pl.DataFrame,
    candidate: str,
    baseline: str = "none",
) -> pl.DataFrame:
    left = daily_scores.filter(pl.col("baseline") == candidate).select(
        "date", "horizon_sec", pl.col("score_bps").alias("candidate_score_bps")
    )
    right = daily_scores.filter(pl.col("baseline") == baseline).select(
        "date", "horizon_sec", pl.col("score_bps").alias("baseline_score_bps")
    )
    return left.join(right, on=["date", "horizon_sec"], how="inner").with_columns(
        (pl.col("candidate_score_bps") - pl.col("baseline_score_bps")).alias("score_diff_bps")
    )


def bootstrap_score_diff(
    diff: pl.DataFrame,
    bootstrap_samples: int = 5_000,
    seed: int = 42,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    for horizon_sec in diff["horizon_sec"].unique().sort():
        values = (
            diff.filter(pl.col("horizon_sec") == horizon_sec)["score_diff_bps"]
            .drop_nulls()
            .to_numpy()
        )
        n = len(values)
        mean = float(values.mean()) if n else np.nan

        if n:
            sample_idx = rng.integers(0, n, size=(bootstrap_samples, n))
            boot_means = values[sample_idx].mean(axis=1)
            ci_low, ci_high = np.quantile(boot_means, [0.05, 0.95])
            bootstrap_prob_gt_zero = float((boot_means > 0).mean())
        else:
            ci_low = ci_high = bootstrap_prob_gt_zero = np.nan

        rows.append(
            {
                "horizon_sec": int(horizon_sec),
                "n_days": n,
                "mean_diff_bps": mean,
                "bootstrap_ci_5_bps": float(ci_low),
                "bootstrap_ci_95_bps": float(ci_high),
                "bootstrap_prob_mean_gt_0": bootstrap_prob_gt_zero,
            }
        )

    return pl.DataFrame(rows)


def _binomial_upper_tail(k: int, n: int, p: float = 0.5) -> float:
    if n <= 0:
        return np.nan
    probs = [
        np.math.comb(n, i) * (p**i) * ((1 - p) ** (n - i))
        for i in range(k, n + 1)
    ]
    return float(sum(probs))


def simple_statistical_tests(
    diff: pl.DataFrame,
    score_col: str = "score_diff_bps",
) -> pl.DataFrame:
    """Simple tests for H0: candidate has no better expected score than baseline.

    Unit of observation should be a day or CV fold, not a trade.
    """

    nd = NormalDist()
    rows = []

    for horizon_sec in diff["horizon_sec"].unique().sort():
        values = (
            diff.filter(pl.col("horizon_sec") == horizon_sec)[score_col]
            .drop_nulls()
            .to_numpy()
        )
        n = len(values)
        mean = float(values.mean()) if n else np.nan
        std = float(values.std(ddof=1)) if n > 1 else np.nan
        se_naive = std / np.sqrt(n) if n > 1 else np.nan
        z_stat = mean / se_naive if se_naive and se_naive > 0 else np.nan
        p_mean_greater_naive = 1 - nd.cdf(z_stat) if np.isfinite(z_stat) else np.nan

        n_nonzero = int((values != 0).sum()) if n else 0
        n_positive = int((values > 0).sum()) if n else 0
        p_sign_greater = _binomial_upper_tail(n_positive, n_nonzero, p=0.5)

        rows.append(
            {
                "horizon_sec": int(horizon_sec),
                "n_blocks": n,
                "mean_diff_bps": mean,
                "std_diff_bps": std,
                "naive_se_bps": se_naive,
                "z_stat_naive": z_stat,
                "p_mean_greater_naive": p_mean_greater_naive,
                "n_positive_blocks": n_positive,
                "n_nonzero_blocks": n_nonzero,
                "p_sign_greater": p_sign_greater,
            }
        )

    return pl.DataFrame(rows)


def random_vs_none_models(filter_prob: float = 0.1, seed: int = 42) -> list[BaselineModel]:
    return [NoneFilter(), RandomFilter(filter_prob=filter_prob, seed=seed)]


def pairwise_model_diffs(
    scores: pl.DataFrame,
    candidate_col: str = "baseline",
    block_cols: Iterable[str] = ("date", "horizon_sec"),
    score_col: str = "score_bps",
) -> pl.DataFrame:
    block_cols = list(block_cols)
    models = scores[candidate_col].unique().sort().to_list()
    rows = []

    for model_a in models:
        for model_b in models:
            if model_a == model_b:
                continue

            left = scores.filter(pl.col(candidate_col) == model_a).select(
                *block_cols,
                pl.col(score_col).alias("score_a_bps"),
            )
            right = scores.filter(pl.col(candidate_col) == model_b).select(
                *block_cols,
                pl.col(score_col).alias("score_b_bps"),
            )
            diff = left.join(right, on=block_cols, how="inner").with_columns(
                pl.lit(model_a).alias("model_a"),
                pl.lit(model_b).alias("model_b"),
                (pl.col("score_a_bps") - pl.col("score_b_bps")).alias("score_diff_bps"),
            )
            rows.append(diff)

    if not rows:
        return pl.DataFrame()
    return pl.concat(rows).select("model_a", "model_b", *block_cols, "score_diff_bps")


def multiple_model_superiority_tests(
    scores: pl.DataFrame,
    candidate_col: str = "baseline",
    block_cols: Iterable[str] = ("date", "horizon_sec"),
    score_col: str = "score_bps",
    alpha: float = 0.05,
) -> pl.DataFrame:
    diffs = pairwise_model_diffs(
        scores,
        candidate_col=candidate_col,
        block_cols=block_cols,
        score_col=score_col,
    )
    if diffs.is_empty():
        return pl.DataFrame()

    rows = []
    n_tests = diffs.select("model_a", "model_b", "horizon_sec").unique().height
    for (model_a, model_b, horizon_sec), group in diffs.group_by(
        "model_a", "model_b", "horizon_sec", maintain_order=True
    ):
        test = simple_statistical_tests(group.select("horizon_sec", "score_diff_bps"))
        if test.is_empty():
            continue
        row = test.with_columns(
            pl.lit(model_a).alias("model_a"),
            pl.lit(model_b).alias("model_b"),
            pl.lit(alpha).alias("alpha"),
            pl.lit(n_tests).alias("n_tests"),
            (pl.col("p_mean_greater_naive") * n_tests).clip(upper_bound=1.0).alias(
                "p_bonferroni"
            ),
            (pl.col("p_mean_greater_naive") < alpha / n_tests).alias(
                "superior_bonferroni"
            ),
        )
        rows.append(row)

    if not rows:
        return pl.DataFrame()

    return pl.concat(rows).select(
        "model_a",
        "model_b",
        "horizon_sec",
        "n_blocks",
        "mean_diff_bps",
        "p_mean_greater_naive",
        "p_sign_greater",
        "p_bonferroni",
        "superior_bonferroni",
        "n_positive_blocks",
        "n_nonzero_blocks",
    )


def model_acceptance_summary(
    scores: pl.DataFrame,
    baseline: str = "none",
    candidate_col: str = "baseline",
    block_cols: Iterable[str] = ("date", "horizon_sec"),
    score_col: str = "score_bps",
    min_positive_block_share: float = 0.55,
) -> pl.DataFrame:
    block_cols = list(block_cols)
    rows = []
    models = [m for m in scores[candidate_col].unique().sort().to_list() if m != baseline]

    for model in models:
        left = scores.filter(pl.col(candidate_col) == model).select(
            *block_cols,
            pl.col(score_col).alias("candidate_score_bps"),
        )
        right = scores.filter(pl.col(candidate_col) == baseline).select(
            *block_cols,
            pl.col(score_col).alias("baseline_score_bps"),
        )
        diff = left.join(right, on=block_cols, how="inner").with_columns(
            (pl.col("candidate_score_bps") - pl.col("baseline_score_bps")).alias(
                "score_diff_bps"
            )
        )

        by_horizon = simple_statistical_tests(diff)
        if by_horizon.is_empty():
            continue

        rows.append(
            by_horizon.with_columns(
                pl.lit(model).alias("model"),
                (
                    (pl.col("mean_diff_bps") > 0)
                    & (pl.col("n_positive_blocks") / pl.col("n_nonzero_blocks")
                       >= min_positive_block_share)
                ).alias("passes_basic_stability")
            )
        )

    if not rows:
        return pl.DataFrame()

    return pl.concat(rows).select(
        "model",
        "horizon_sec",
        "n_blocks",
        "mean_diff_bps",
        "n_positive_blocks",
        "n_nonzero_blocks",
        "p_mean_greater_naive",
        "p_sign_greater",
        "passes_basic_stability",
    )

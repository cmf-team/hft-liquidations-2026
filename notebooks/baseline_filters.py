from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import numpy as np
import polars as pl

from markout_score import (
    HORIZONS_SEC,
    US_IN_SECOND,
    finalize_score_totals,
    iter_time_chunks,
    markout_frame,
    normalize_lazy,
    score_totals_many,
)


def _collect_liquidations(
    liq: pl.DataFrame | pl.LazyFrame,
    start_us: int,
    end_us: int,
    shift_us: int = 0,
) -> pl.DataFrame:
    return (
        normalize_lazy(liq)
        .with_columns((pl.col("timestamp") + shift_us).alias("timestamp"))
        .filter(pl.col("timestamp").is_between(start_us, end_us, closed="both"))
        .select("timestamp", "side", (pl.col("price") * pl.col("amount")).alias("notional"))
        .sort("timestamp")
        .collect()
    )


def _window_sums(
    event_ts: np.ndarray,
    event_values: np.ndarray,
    query_ts: np.ndarray,
    window_us: int,
) -> np.ndarray:
    if len(event_ts) == 0:
        return np.zeros(len(query_ts), dtype=float)

    csum = np.concatenate([[0.0], np.cumsum(event_values, dtype=float)])
    right = np.searchsorted(event_ts, query_ts, side="right")
    left = np.searchsorted(event_ts, query_ts - window_us, side="right")
    return csum[right] - csum[left]


class BaselineModel(ABC):
    """Minimal fit/predict interface for rule-based filters."""

    name: str

    def fit(
        self,
        trades: pl.DataFrame | pl.LazyFrame,
        bbo: pl.DataFrame | pl.LazyFrame,
        liq_binance: pl.DataFrame | pl.LazyFrame,
        liq_bybit: pl.DataFrame | pl.LazyFrame,
        start: str | datetime | int | None = None,
        end: str | datetime | int | None = None,
    ) -> BaselineModel:
        return self

    @abstractmethod
    def predict(
        self,
        markouts: pl.DataFrame,
        liq_binance: pl.DataFrame | pl.LazyFrame,
        liq_bybit: pl.DataFrame | pl.LazyFrame,
    ) -> np.ndarray:
        """Return int8 array: 0 keep trade, 1 filter trade."""


@dataclass
class NoneFilter(BaselineModel):
    name: str = "none"

    def predict(
        self,
        markouts: pl.DataFrame,
        liq_binance: pl.DataFrame | pl.LazyFrame,
        liq_bybit: pl.DataFrame | pl.LazyFrame,
    ) -> np.ndarray:
        return np.zeros(markouts.height, dtype=np.int8)


@dataclass
class RandomFilter(BaselineModel):
    filter_prob: float = 0.1
    seed: int = 42
    name: str = "random"

    def fit(
        self,
        trades: pl.DataFrame | pl.LazyFrame,
        bbo: pl.DataFrame | pl.LazyFrame,
        liq_binance: pl.DataFrame | pl.LazyFrame,
        liq_bybit: pl.DataFrame | pl.LazyFrame,
        start: str | datetime | int | None = None,
        end: str | datetime | int | None = None,
    ) -> RandomFilter:
        self._rng = np.random.default_rng(self.seed)
        return self

    def predict(
        self,
        markouts: pl.DataFrame,
        liq_binance: pl.DataFrame | pl.LazyFrame,
        liq_bybit: pl.DataFrame | pl.LazyFrame,
    ) -> np.ndarray:
        if not hasattr(self, "_rng"):
            self._rng = np.random.default_rng(self.seed)
        return (self._rng.random(markouts.height) < self.filter_prob).astype(np.int8)


@dataclass
class OppositeLiquidationFilter(BaselineModel):
    source: str
    window_sec: int = 300
    threshold_usd: float = 100_000

    def __post_init__(self) -> None:
        if self.source not in {"binance", "bybit", "any"}:
            raise ValueError("source must be one of: binance, bybit, any")
        self.name = f"{self.source}_opposite_liq_{self.window_sec}s_{int(self.threshold_usd)}"

    def predict(
        self,
        markouts: pl.DataFrame,
        liq_binance: pl.DataFrame | pl.LazyFrame,
        liq_bybit: pl.DataFrame | pl.LazyFrame,
    ) -> np.ndarray:
        start_us = int(markouts["timestamp"].min()) - self.window_sec * US_IN_SECOND
        end_us = int(markouts["timestamp"].max())

        query_ts = markouts["timestamp"].to_numpy()
        sides = markouts["side"].to_numpy()

        filters = []
        if self.source in {"binance", "any"}:
            liq_b = _collect_liquidations(liq_binance, start_us, end_us)
            filters.append(self._predict_one_source(liq_b, query_ts, sides, markouts.height))
            del liq_b

        if self.source in {"bybit", "any"}:
            liq_y = _collect_liquidations(liq_bybit, start_us, end_us, shift_us=200_000)
            filters.append(self._predict_one_source(liq_y, query_ts, sides, markouts.height))
            del liq_y

        if not filters:
            return np.zeros(markouts.height, dtype=np.int8)

        result = np.maximum.reduce(filters).astype(np.int8)
        del query_ts, sides, filters
        gc.collect()
        return result

    def _predict_one_source(
        self,
        liq: pl.DataFrame,
        query_ts: np.ndarray,
        sides: np.ndarray,
        n_rows: int,
    ) -> np.ndarray:
        if liq.height == 0:
            return np.zeros(n_rows, dtype=np.int8)

        liq_ts = liq["timestamp"].to_numpy()
        liq_side = liq["side"].to_numpy()
        notional = liq["notional"].to_numpy()
        window_us = self.window_sec * US_IN_SECOND

        buy_pressure = _window_sums(
            liq_ts,
            np.where(liq_side == "buy", notional, 0.0),
            query_ts,
            window_us,
        )
        sell_pressure = _window_sums(
            liq_ts,
            np.where(liq_side == "sell", notional, 0.0),
            query_ts,
            window_us,
        )

        return np.where(
            ((sides == "buy") & (sell_pressure >= self.threshold_usd))
            | ((sides == "sell") & (buy_pressure >= self.threshold_usd)),
            1,
            0,
        ).astype(np.int8)


def default_baseline_models(
    window_sec: int = 300,
    threshold_usd: float = 100_000,
    random_filter_prob: float = 0.1,
    random_seed: int = 42,
) -> list[BaselineModel]:
    return [
        NoneFilter(),
        RandomFilter(filter_prob=random_filter_prob, seed=random_seed),
        OppositeLiquidationFilter("binance", window_sec=window_sec, threshold_usd=threshold_usd),
        OppositeLiquidationFilter("bybit", window_sec=window_sec, threshold_usd=threshold_usd),
        OppositeLiquidationFilter("any", window_sec=window_sec, threshold_usd=threshold_usd),
    ]


def evaluate_models_streaming(
    models: Iterable[BaselineModel],
    trades: pl.DataFrame | pl.LazyFrame,
    bbo: pl.DataFrame | pl.LazyFrame,
    liq_binance: pl.DataFrame | pl.LazyFrame,
    liq_bybit: pl.DataFrame | pl.LazyFrame,
    start: str | datetime | int,
    end: str | datetime | int,
    number_of_days: float,
    horizons_sec: Iterable[int] = HORIZONS_SEC,
    chunk_days: float = 1.0,
    fit_start: str | datetime | int | None = None,
    fit_end: str | datetime | int | None = None,
) -> pl.DataFrame:
    models = list(models)
    for model in models:
        model.fit(
            trades,
            bbo,
            liq_binance,
            liq_bybit,
            start=fit_start,
            end=fit_end,
        )

    total_rows = []
    model_names = [model.name for model in models]
    filter_cols = [f"filter__{idx}" for idx in range(len(models))]

    for chunk_start, chunk_end in iter_time_chunks(start, end, chunk_days):
        for horizon_sec in horizons_sec:
            markouts = markout_frame(
                trades,
                bbo,
                horizon_sec,
                start=chunk_start,
                end=chunk_end,
            ).collect()

            if markouts.height == 0:
                del markouts
                gc.collect()
                continue

            predictions = [
                pl.Series(filter_col, model.predict(markouts, liq_binance, liq_bybit))
                for filter_col, model in zip(filter_cols, models)
            ]
            markouts = markouts.with_columns(predictions)

            totals = score_totals_many(markouts, filter_cols).with_columns(
                pl.lit(horizon_sec).alias("horizon_sec"),
                pl.Series("baseline", model_names),
            ).drop("filter_col")
            total_rows.append(totals)

            del predictions, totals, markouts
            gc.collect()

    if not total_rows:
        return pl.DataFrame()

    totals = pl.concat(total_rows)
    result = finalize_score_totals(
        totals,
        number_of_days=number_of_days,
        group_cols=["baseline", "horizon_sec"],
    ).with_columns(
        (pl.col("filtered_turnover") / pl.col("all_turnover")).alias("filtered_turnover_share")
    )

    result = result.select(
        "baseline",
        "horizon_sec",
        "score_bps",
        "pnl_all_bps",
        "pnl_kept_bps",
        "pnl_filtered_bps",
        "bad_trade_capture",
        "good_trade_leakage",
        "hit_rate_all",
        "hit_rate_kept",
        "hit_rate_filtered",
        "avg_win_all_bps",
        "avg_loss_all_bps",
        "avg_win_kept_bps",
        "avg_loss_kept_bps",
        "avg_win_filtered_bps",
        "avg_loss_filtered_bps",
        "filtered_turnover_share",
        "kept_turnover_per_day",
        "turnover_constraint_ok",
        "n_trades",
        "number_of_days",
    ).sort("horizon_sec", "baseline")

    del totals, total_rows
    gc.collect()
    return result

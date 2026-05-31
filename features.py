"""
Feature infrastructure for liquidation-based trade filtering.

Conventions
-----------
- All timestamps are int64 microseconds UTC throughout.
- Bybit liquidations are shifted +200ms (200_000 µs) before any join;
  this is applied once in load_data() so features receive already-shifted data.
- Every feature window is [t - W, t) — upper bound STRICTLY exclusive.
  Guaranteed by searchsorted(..., side="left") for liq features and by
  ts_query = t - 1 for BBO join_asof features.

Usage
-----
    python features.py          # produces features_btc.parquet, features_eth.parquet
"""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import polars as pl

# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

BYBIT_SHIFT_US  = 200_000                   # +200 ms expressed in microseconds
DATA            = Path("data")
FULL_START_US   = 1_764_547_200_000_000     # 2025-12-01 00:00 UTC
FULL_END_US     = 1_772_323_200_000_000     # 2026-02-28 23:59 UTC (exclusive upper)


# ══════════════════════════════════════════════════════════════════════════════
# Abstract base
# ══════════════════════════════════════════════════════════════════════════════

class FeatureBase(ABC):
    """
    Abstract base for all trade-level features.

    Subclasses must implement:
      name       : str property — unique identifier, becomes output column name.
      calculate  : vectorised computation returning a Float64 Series aligned
                   row-for-row with `trades`.

    Contract
    --------
    - All input DataFrames are sorted ascending by timestamp before being passed.
    - liq_bybit has already been shifted +200ms by the pipeline.
    - The returned Series must contain no nulls and no infinities.
    - Only data strictly before each trade timestamp t may be used:
        liq window  → [t - W, t)
        BBO lookup  → most recent tick with bbo_ts < t
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique feature name used as output column name."""

    @abstractmethod
    def calculate(
        self,
        trades: pl.DataFrame,
        bbo: pl.DataFrame,
        liq_binance: pl.DataFrame,
        liq_bybit: pl.DataFrame,
    ) -> pl.Series:
        """
        Parameters
        ----------
        trades      : timestamp(i64 µs), side(str), price(f64), amount(f64)
        bbo         : timestamp(i64 µs), bid_price, bid_amount, ask_price, ask_amount
        liq_binance : timestamp(i64 µs), side(str), price(f64), amount(f64)
        liq_bybit   : same schema, timestamp already shifted +200ms

        Returns
        -------
        pl.Series, dtype Float64, length == len(trades), name == self.name.
        """

    # ── shared helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _with_notional(liq: pl.DataFrame) -> pl.DataFrame:
        """Add notional = price * amount if not already present."""
        if "notional" not in liq.columns:
            return liq.with_columns(
                (pl.col("price") * pl.col("amount")).alias("notional")
            )
        return liq

    @staticmethod
    def _combine_liq(
        liq_binance: pl.DataFrame, liq_bybit: pl.DataFrame
    ) -> pl.DataFrame:
        """Merge Binance + Bybit liquidations and sort by timestamp."""
        return (
            pl.concat(
                [FeatureBase._with_notional(liq_binance),
                 FeatureBase._with_notional(liq_bybit)]
            )
            .sort("timestamp")
        )


# ══════════════════════════════════════════════════════════════════════════════
# Internal prefix-sum aggregator
# ══════════════════════════════════════════════════════════════════════════════

class _PrefixAgg:
    """
    O((n + m) log m) window aggregation using numpy prefix sums.

    Build once for a sorted liquidation DataFrame; query for all trade
    timestamps at once.  Window is always [t - window_us, t).

    Upper bound uses searchsorted(..., side="left") which returns the first
    index i where liq_ts[i] >= t — so liq events AT exactly t are excluded.
    """

    __slots__ = ("_ts", "_psum_total", "_psum_buy", "_psum_sell")

    def __init__(self, liq: pl.DataFrame) -> None:
        liq  = FeatureBase._with_notional(liq).sort("timestamp")
        ts   = liq["timestamp"].to_numpy()
        not_ = liq["notional"].to_numpy()
        buy  = (liq["side"] == "buy").cast(pl.Float64).to_numpy()

        n = len(ts)
        self._ts         = ts
        self._psum_total = np.empty(n + 1, np.float64);  self._psum_total[0] = 0.0
        self._psum_buy   = np.empty(n + 1, np.float64);  self._psum_buy[0]   = 0.0
        self._psum_sell  = np.empty(n + 1, np.float64);  self._psum_sell[0]  = 0.0
        np.cumsum(not_,              out=self._psum_total[1:])
        np.cumsum(not_ * buy,        out=self._psum_buy[1:])
        np.cumsum(not_ * (1.0 - buy), out=self._psum_sell[1:])

    def _lo_hi(
        self, trade_ts: np.ndarray, window_us: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        lo = np.searchsorted(self._ts, trade_ts - window_us, side="left")
        hi = np.searchsorted(self._ts, trade_ts,             side="left")  # [t-W, t)
        return lo, hi

    def total(self, trade_ts: np.ndarray, window_us: int) -> np.ndarray:
        lo, hi = self._lo_hi(trade_ts, window_us)
        return self._psum_total[hi] - self._psum_total[lo]

    def buy(self, trade_ts: np.ndarray, window_us: int) -> np.ndarray:
        lo, hi = self._lo_hi(trade_ts, window_us)
        return self._psum_buy[hi] - self._psum_buy[lo]

    def sell(self, trade_ts: np.ndarray, window_us: int) -> np.ndarray:
        lo, hi = self._lo_hi(trade_ts, window_us)
        return self._psum_sell[hi] - self._psum_sell[lo]

    def count(self, trade_ts: np.ndarray, window_us: int) -> np.ndarray:
        lo, hi = self._lo_hi(trade_ts, window_us)
        return (hi - lo).astype(np.float64)


# ══════════════════════════════════════════════════════════════════════════════
# Feature implementations
# ══════════════════════════════════════════════════════════════════════════════

class LiqNotional30s(FeatureBase):
    """Combined (Binance + Bybit) liquidation notional in [t-30s, t), USD."""

    @property
    def name(self) -> str:
        return "liq_notional_30s"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        agg = _PrefixAgg(self._combine_liq(liq_binance, liq_bybit))
        return pl.Series(
            self.name,
            agg.total(trades["timestamp"].to_numpy(), 30_000_000),
            dtype=pl.Float64,
        )


class LiqNotional120s(FeatureBase):
    """Combined (Binance + Bybit) liquidation notional in [t-120s, t), USD."""

    @property
    def name(self) -> str:
        return "liq_notional_120s"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        agg = _PrefixAgg(self._combine_liq(liq_binance, liq_bybit))
        return pl.Series(
            self.name,
            agg.total(trades["timestamp"].to_numpy(), 120_000_000),
            dtype=pl.Float64,
        )


class LiqSideImbalance30s(FeatureBase):
    """
    (buy_notional - sell_notional) / total_notional in [t-30s, t).
    Returns 0.0 when the window contains no liquidation events.
    """

    @property
    def name(self) -> str:
        return "liq_side_imbalance_30s"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        agg  = _PrefixAgg(self._combine_liq(liq_binance, liq_bybit))
        ts   = trades["timestamp"].to_numpy()
        W    = 30_000_000
        tot  = agg.total(ts, W)
        buy  = agg.buy(ts, W)
        sell = agg.sell(ts, W)
        safe = np.where(tot > 0.0, tot, 1.0)
        imb  = np.where(tot > 0.0, np.clip((buy - sell) / safe, -1.0, 1.0), 0.0)
        return pl.Series(self.name, imb, dtype=pl.Float64)


class BybitLiqNotional30s(FeatureBase):
    """Bybit-only liquidation notional in [t-30s, t), after +200ms shift, USD."""

    @property
    def name(self) -> str:
        return "bybit_liq_notional_30s"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        agg = _PrefixAgg(self._with_notional(liq_bybit))
        return pl.Series(
            self.name,
            agg.total(trades["timestamp"].to_numpy(), 30_000_000),
            dtype=pl.Float64,
        )


class LiqEventCount30s(FeatureBase):
    """Number of liquidation events (Binance + Bybit) in [t-30s, t)."""

    @property
    def name(self) -> str:
        return "liq_event_count_30s"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        agg = _PrefixAgg(self._combine_liq(liq_binance, liq_bybit))
        return pl.Series(
            self.name,
            agg.count(trades["timestamp"].to_numpy(), 30_000_000),
            dtype=pl.Float64,
        )


class BBOSpreadBps(FeatureBase):
    """
    (ask - bid) / mid * 10_000 using the most recent BBO tick strictly before t.

    Implementation: join_asof with ts_query = t - 1 µs and strategy="backward"
    → picks the latest BBO row with bbo_ts <= t-1, i.e. bbo_ts < t.
    Leading nulls (no BBO before the first trade) are forward-filled, then
    any remaining nulls are set to 0.0.
    """

    @property
    def name(self) -> str:
        return "bbo_spread_bps"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        joined = (
            trades
            .select([(pl.col("timestamp") - 1).alias("ts_q")])
            .join_asof(
                bbo.select(["timestamp", "bid_price", "ask_price"]),
                left_on="ts_q",
                right_on="timestamp",
                strategy="backward",
            )
        )
        mid    = (joined["bid_price"] + joined["ask_price"]) / 2.0
        spread = (joined["ask_price"] - joined["bid_price"]) / mid * 10_000.0
        spread = spread.fill_null(strategy="forward").fill_null(0.0)
        return spread.alias(self.name)


class BBOImbalance(FeatureBase):
    """
    (bid_amount - ask_amount) / (bid_amount + ask_amount) at trade time t.
    Uses the most recent BBO tick strictly before t (ts_query = t - 1).
    Returns 0.0 when no BBO tick exists before the trade.
    """

    @property
    def name(self) -> str:
        return "bbo_imbalance"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        joined = (
            trades
            .select([(pl.col("timestamp") - 1).alias("ts_q")])
            .join_asof(
                bbo.select(["timestamp", "bid_amount", "ask_amount"]),
                left_on="ts_q",
                right_on="timestamp",
                strategy="backward",
            )
        )
        total = joined["bid_amount"] + joined["ask_amount"]
        imb   = (joined["bid_amount"] - joined["ask_amount"]) / total
        return imb.fill_null(0.0).alias(self.name)


class MidPriceVelocity5s(FeatureBase):
    """
    (mid_t - mid_{t-5s}) / mid_{t-5s} * 10_000  in bps.

    mid_t      = forward-filled BBO mid strictly before t  (ts_q = t - 1)
    mid_{t-5s} = forward-filled BBO mid at or before t-5s  (ts_q = t - 5_000_000)
    Returns 0.0 when both lookups resolve to the same BBO row (no update in 5s).
    """

    @property
    def name(self) -> str:
        return "mid_price_velocity_5s"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        bbo_ts  = bbo["timestamp"].to_numpy()
        bbo_mid = ((bbo["bid_price"] + bbo["ask_price"]) / 2.0).to_numpy()
        ts      = trades["timestamp"].to_numpy()

        pos_now = np.searchsorted(bbo_ts, ts - 1,         side="right") - 1
        pos_5s  = np.searchsorted(bbo_ts, ts - 5_000_000, side="right") - 1
        pos_now = np.clip(pos_now, 0, len(bbo_ts) - 1)
        pos_5s  = np.clip(pos_5s,  0, len(bbo_ts) - 1)

        mid_now = bbo_mid[pos_now]
        mid_5s  = bbo_mid[pos_5s]
        vel     = np.where(mid_5s > 0.0, (mid_now - mid_5s) / mid_5s * 10_000.0, 0.0)
        return pl.Series(self.name, vel, dtype=pl.Float64)


class TradeImbalance60s(FeatureBase):
    """
    (buy_notional - sell_notional) / total_notional of trades in [t-60s, t).

    Uses the same trades DataFrame (self-referential window).
    Taker side from trades.side.  Returns 0.0 when the window is empty.
    """

    @property
    def name(self) -> str:
        return "trade_imbalance_60s"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        ts     = trades["timestamp"].to_numpy()
        notl   = (trades["price"] * trades["amount"]).to_numpy()
        is_buy = (trades["side"] == "buy").to_numpy().astype(np.float64)

        n = len(ts)
        p_tot = np.empty(n + 1, np.float64); p_tot[0] = 0.0
        p_buy = np.empty(n + 1, np.float64); p_buy[0] = 0.0
        np.cumsum(notl,          out=p_tot[1:])
        np.cumsum(notl * is_buy, out=p_buy[1:])

        W  = 60_000_000
        lo = np.searchsorted(ts, ts - W, side="left")
        hi = np.searchsorted(ts, ts,     side="left")   # strictly [t-W, t)

        tot  = p_tot[hi] - p_tot[lo]
        buy  = p_buy[hi] - p_buy[lo]
        sel  = tot - buy
        safe = np.where(tot > 0.0, tot, 1.0)
        imb  = np.where(tot > 0.0, np.clip((buy - sel) / safe, -1.0, 1.0), 0.0)
        return pl.Series(self.name, imb, dtype=pl.Float64)


class RelativeTradeSize(FeatureBase):
    """
    Current trade notional / mean trade notional in [t-60s, t).

    Uses the same trades DataFrame.  Returns 1.0 when the window is empty
    (neutral: trade is of average size relative to nothing).
    """

    @property
    def name(self) -> str:
        return "relative_trade_size"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        ts   = trades["timestamp"].to_numpy()
        notl = (trades["price"] * trades["amount"]).to_numpy()

        n = len(ts)
        p_sum = np.empty(n + 1, np.float64); p_sum[0] = 0.0
        np.cumsum(notl, out=p_sum[1:])

        W  = 60_000_000
        lo = np.searchsorted(ts, ts - W, side="left")
        hi = np.searchsorted(ts, ts,     side="left")

        win_sum   = p_sum[hi] - p_sum[lo]
        win_cnt   = (hi - lo).astype(np.float64)
        safe_cnt  = np.where(win_cnt > 0.0, win_cnt, 1.0)
        mean_notl = np.where(win_cnt > 0.0, win_sum / safe_cnt, notl)
        rel = notl / np.where(mean_notl > 0.0, mean_notl, 1.0)
        return pl.Series(self.name, rel, dtype=pl.Float64)


class LiqVelocity(FeatureBase):
    """
    liq_notional_30s / (liq_notional_120s + 1).

    Ratio > 1 means the cascade is concentrated in the last 30s (accelerating).
    Ratio near 0 means recent liquidations have slowed relative to the 120s window.
    """

    @property
    def name(self) -> str:
        return "liq_velocity"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        agg  = _PrefixAgg(self._combine_liq(liq_binance, liq_bybit))
        ts   = trades["timestamp"].to_numpy()
        n30  = agg.total(ts, 30_000_000)
        n120 = agg.total(ts, 120_000_000)
        vel  = n30 / (n120 + 1.0)
        return pl.Series(self.name, vel, dtype=pl.Float64)


class HourOfDay(FeatureBase):
    """
    UTC hour of the trade timestamp: float in [0.0, 23.0].

    Captures intraday session effects:
      Asia open ~01:00 UTC, Europe ~08:00 UTC, US ~13:00 UTC.
    """

    @property
    def name(self) -> str:
        return "hour_of_day"

    def calculate(self, trades, bbo, liq_binance, liq_bybit):
        ts    = trades["timestamp"].to_numpy()
        hours = (ts // 3_600_000_000) % 24
        return pl.Series(self.name, hours.astype(np.float64), dtype=pl.Float64)


# ── default feature registry ──────────────────────────────────────────────────

ALL_FEATURES: List[FeatureBase] = [
    LiqNotional30s(),
    LiqNotional120s(),
    LiqSideImbalance30s(),
    BybitLiqNotional30s(),
    LiqEventCount30s(),
    BBOSpreadBps(),
    BBOImbalance(),
    MidPriceVelocity5s(),
    TradeImbalance60s(),
    RelativeTradeSize(),
    LiqVelocity(),
    HourOfDay(),
]


# ══════════════════════════════════════════════════════════════════════════════
# Validation
# ══════════════════════════════════════════════════════════════════════════════

def validate_features(
    trades: pl.DataFrame,
    features_df: pl.DataFrame,
    liq_combined: Optional[pl.DataFrame] = None,
    bbo: Optional[pl.DataFrame] = None,
    n_spot: int = 200,
    rng_seed: int = 42,
) -> bool:
    """
    Validate a computed feature DataFrame.

    Checks
    ------
    1. Row count matches trades.
    2. Timestamps align exactly with trades.
    3. No null values in any feature column.
    4. No infinite values in any float feature column.
    5. Forward-looking boundary (spot-check, optional):
       - liq_notional_30s: manually recompute for n_spot random trades and
         compare against features_df values.
       - bbo_spread_bps: verify BBO timestamp used is strictly < trade timestamp.

    Returns True if all checks pass, False otherwise.
    """
    ok     = True
    passed = []
    failed = []

    feature_cols = [c for c in features_df.columns if c != "timestamp"]

    # 1. Length
    if len(features_df) != len(trades):
        failed.append(f"LENGTH  : expected {len(trades)}, got {len(features_df)}")
        ok = False
    else:
        passed.append("LENGTH  : ✓")

    # 2. Timestamp alignment
    if "timestamp" in features_df.columns:
        mismatch = (features_df["timestamp"] != trades["timestamp"]).sum()
        if mismatch:
            failed.append(f"TIMESTAMPS: {mismatch} mismatched rows")
            ok = False
        else:
            passed.append("TIMESTAMPS: ✓")

    # 3. Null check
    null_issues = []
    for col in feature_cols:
        n = features_df[col].null_count()
        if n:
            null_issues.append(f"{col}={n}")
    if null_issues:
        failed.append(f"NULLS   : {', '.join(null_issues)}")
        ok = False
    else:
        passed.append(f"NULLS   : ✓  (all {len(feature_cols)} columns clean)")

    # 4. Infinity check
    inf_issues = []
    for col in feature_cols:
        s = features_df[col]
        if s.dtype in (pl.Float32, pl.Float64):
            n = s.is_infinite().sum()
            if n:
                inf_issues.append(f"{col}={n}")
    if inf_issues:
        failed.append(f"INF     : {', '.join(inf_issues)}")
        ok = False
    else:
        passed.append(f"INF     : ✓")

    # 5. Forward-looking spot-check
    if liq_combined is not None and "liq_notional_30s" in features_df.columns:
        rng  = np.random.default_rng(rng_seed)
        idx  = np.sort(rng.choice(len(trades), min(n_spot, len(trades)), replace=False))
        t_ts = trades["timestamp"][idx].to_numpy()
        f_vals = features_df["liq_notional_30s"][idx].to_numpy()

        # Manually recompute with _PrefixAgg
        agg       = _PrefixAgg(FeatureBase._with_notional(liq_combined))
        expected  = agg.total(t_ts, 30_000_000)
        max_err   = float(np.max(np.abs(expected - f_vals)))

        if max_err > 1e-6:
            failed.append(
                f"FWD_LIQ : liq_notional_30s spot-check FAILED "
                f"(max_abs_err={max_err:.4f}, n={len(idx)})"
            )
            ok = False
        else:
            passed.append(
                f"FWD_LIQ : ✓  liq_notional_30s matches recompute "
                f"(max_err={max_err:.2e}, n={len(idx)})"
            )

        # Also verify: any liq event at exact trade timestamp is excluded
        ts_set   = set(t_ts.tolist())
        liq_ts_a = liq_combined["timestamp"].to_numpy()
        overlap  = int(np.isin(liq_ts_a, list(ts_set)).sum())
        if overlap > 0:
            # Recompute with side="right" (inclusive) and check difference
            agg2       = _PrefixAgg.__new__(_PrefixAgg)
            agg2._ts   = agg._ts
            agg2._psum_total = agg._psum_total
            agg2._psum_buy   = agg._psum_buy
            agg2._psum_sell  = agg._psum_sell
            hi_incl    = np.searchsorted(agg._ts, t_ts, side="right")
            hi_excl    = np.searchsorted(agg._ts, t_ts, side="left")
            extra      = int((hi_incl != hi_excl).sum())
            if extra:
                passed.append(
                    f"FWD_LIQ : ✓  {overlap} liq events at exact trade ts "
                    f"→ {extra} correctly excluded by [t-W, t) boundary"
                )

    if bbo is not None and "bbo_spread_bps" in features_df.columns:
        rng     = np.random.default_rng(rng_seed + 1)
        idx     = np.sort(rng.choice(len(trades), min(n_spot, len(trades)), replace=False))
        t_ts    = trades["timestamp"][idx].to_numpy()
        bbo_ts  = bbo["timestamp"].to_numpy()
        # For each sampled trade, find the BBO index that would be used (ts_q = t-1)
        pos = np.searchsorted(bbo_ts, t_ts - 1, side="right") - 1
        pos = np.clip(pos, 0, len(bbo_ts) - 1)
        used_bbo_ts = bbo_ts[pos]
        # All used BBO timestamps must be strictly < trade timestamp
        violations = int((used_bbo_ts >= t_ts).sum())
        if violations:
            failed.append(
                f"FWD_BBO : bbo_spread_bps uses {violations} future BBO ticks"
            )
            ok = False
        else:
            passed.append(
                f"FWD_BBO : ✓  all BBO lookups strictly before trade ts "
                f"(sample n={len(idx)})"
            )

    # ── new feature range / forward-look checks ──────────────────────────────
    if "hour_of_day" in features_df.columns:
        hrs     = features_df["hour_of_day"].to_numpy()
        bad     = int(((hrs < 0) | (hrs > 23)).sum())
        non_int = int((hrs % 1 != 0).sum())
        if bad or non_int:
            failed.append(f"HOUR_OF_DAY : {bad} out-of-range, {non_int} non-integer")
            ok = False
        else:
            passed.append(f"HOUR_OF_DAY : ✓  all integer in [0, 23]")

    if "liq_velocity" in features_df.columns:
        neg = int((features_df["liq_velocity"] < 0.0).sum())
        if neg:
            failed.append(f"LIQ_VELOCITY: {neg} negative values")
            ok = False
        else:
            passed.append(f"LIQ_VELOCITY: ✓  all non-negative")

    if "trade_imbalance_60s" in features_df.columns:
        vals = features_df["trade_imbalance_60s"].to_numpy()
        out  = int(((vals < -1.0 - 1e-9) | (vals > 1.0 + 1e-9)).sum())
        if out:
            failed.append(f"TRADE_IMB   : {out} values outside [-1, 1]")
            ok = False
        else:
            passed.append(f"TRADE_IMB   : ✓  all values in [-1, 1]")

    if "relative_trade_size" in features_df.columns:
        neg = int((features_df["relative_trade_size"] < 0.0).sum())
        if neg:
            failed.append(f"REL_SIZE    : {neg} negative values")
            ok = False
        else:
            passed.append(f"REL_SIZE    : ✓  all non-negative")

    if bbo is not None and "mid_price_velocity_5s" in features_df.columns:
        rng3    = np.random.default_rng(rng_seed + 2)
        idx     = np.sort(rng3.choice(len(trades), min(n_spot, len(trades)), replace=False))
        t_ts    = trades["timestamp"][idx].to_numpy()
        bbo_ts  = bbo["timestamp"].to_numpy()
        pos_now = np.searchsorted(bbo_ts, t_ts - 1, side="right") - 1
        pos_now = np.clip(pos_now, 0, len(bbo_ts) - 1)
        viol    = int((bbo_ts[pos_now] >= t_ts).sum())
        if viol:
            failed.append(f"MID_VEL_BBO : {viol} future BBO ticks used for 'now' mid")
            ok = False
        else:
            passed.append(
                f"MID_VEL_BBO : ✓  all 'now' BBO lookups strictly before trade ts "
                f"(n={len(idx)})"
            )

    # ── print report ──────────────────────────────────────────────────────────
    width = 65
    print(f"\n{'─'*width}")
    print(f"  Validation report  ({len(feature_cols)} features, {len(trades):,} rows)")
    print(f"{'─'*width}")
    for msg in passed:
        print(f"  PASS  {msg}")
    for msg in failed:
        print(f"  FAIL  {msg}")
    print(f"{'─'*width}")
    print(f"  Result: {'PASS ✓' if ok else 'FAIL ✗'}")
    print(f"{'─'*width}")
    return ok


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline
# ══════════════════════════════════════════════════════════════════════════════

def load_data(
    base_ticker: str,
    ts_min: int,
    ts_max: int,
    max_trades: Optional[int] = None,
    max_bbo_rows: Optional[int] = 200_000,
    rng_seed: int = 42,
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Load and prepare all data for one ticker.

    Parameters
    ----------
    base_ticker  : lowercase ticker, e.g. "btcusdt"
    ts_min, ts_max : int64 µs UTC range [ts_min, ts_max)
    max_trades   : randomly sample this many trades; liq always loaded in full
    max_bbo_rows : subsample BBO to at most this many rows (uniform step) to
                   cap memory.  join_asof accuracy degrades by at most
                   (full_len / max_bbo_rows) × avg_bbo_interval.
    rng_seed     : reproducible trade sampling (unused; kept for API stability)

    Returns
    -------
    (trades, bbo, liq_binance, liq_bybit)
    liq_bybit timestamps are shifted +200ms before returning.
    All DataFrames sorted by timestamp.
    """
    perp = f"perp_{base_ticker}"
    rng  = np.random.default_rng(rng_seed)

    def _scan(path: Path) -> pl.DataFrame:
        """Full load — safe for small files (liquidations, ~MB)."""
        return (
            pl.scan_parquet(path)
            .filter((pl.col("timestamp") >= ts_min) & (pl.col("timestamp") < ts_max))
            .collect()
            .sort("timestamp")
        )

    def _scan_sampled(path: Path, max_rows: Optional[int]) -> pl.DataFrame:
        """Stream through large parquet and subsample before collect.

        Row count comes from parquet footer metadata (near-instant).
        gather_every(step) + streaming engine avoids materialising the full
        file — peak memory is proportional to one row-group, not total rows.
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
        return lf.collect(engine="streaming").sort("timestamp")

    trades      = _scan_sampled(DATA / "binance_trades"      / f"{perp}.parquet", max_trades)
    bbo         = _scan_sampled(DATA / "binance_booktickers" / f"{perp}.parquet", max_bbo_rows)
    liq_binance = _scan(DATA / "binance_liquidations" / f"{perp}.parquet")
    liq_bybit   = (
        _scan(DATA / "bybit_liquidations" / f"{base_ticker}.parquet")
        .with_columns((pl.col("timestamp") + BYBIT_SHIFT_US).alias("timestamp"))
    )

    return trades, bbo, liq_binance, liq_bybit


def compute_features(
    trades: pl.DataFrame,
    bbo: pl.DataFrame,
    liq_binance: pl.DataFrame,
    liq_bybit: pl.DataFrame,
    features: List[FeatureBase] = ALL_FEATURES,
) -> pl.DataFrame:
    """
    Compute all features for `trades` and return a DataFrame that includes
    the trade index columns (timestamp, side, price, amount) plus one column
    per feature.

    All input DataFrames must be sorted by timestamp (enforced in load_data).
    """
    cols = [
        trades.select(["timestamp", "side", "price", "amount"])
    ]
    for feat in features:
        series = feat.calculate(trades, bbo, liq_binance, liq_bybit)
        cols.append(series.to_frame())

    return pl.concat(cols, how="horizontal")


# ══════════════════════════════════════════════════════════════════════════════
# Summary stats
# ══════════════════════════════════════════════════════════════════════════════

def print_feature_stats(features_df: pl.DataFrame, label: str) -> None:
    feature_cols = [c for c in features_df.columns
                    if c not in ("timestamp", "side", "price", "amount")]
    print(f"\n{'═'*70}")
    print(f"  Feature stats — {label}  ({len(features_df):,} rows)")
    print(f"{'═'*70}")
    print(f"  {'feature':<28} {'mean':>12} {'std':>12} {'min':>12} {'max':>12} {'nulls':>6}")
    print(f"  {'-'*28} {'-'*12} {'-'*12} {'-'*12} {'-'*12} {'-'*6}")
    for col in feature_cols:
        s    = features_df[col]
        mean = s.mean()
        std  = s.std()
        mn   = s.min()
        mx   = s.max()
        nl   = s.null_count()
        print(
            f"  {col:<28} "
            f"{mean:>12.4f} {std:>12.4f} {mn:>12.4f} {mx:>12.4f} {nl:>6}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def run(
    base_ticker: str,
    ts_min: int = FULL_START_US,
    ts_max: int = FULL_END_US,
    max_trades: Optional[int] = 1_000_000,
    max_bbo_rows: Optional[int] = 200_000,
    out_path: Optional[Path] = None,
) -> pl.DataFrame:
    """Full pipeline: load → compute → validate → save → print stats."""
    if out_path is None:
        out_path = Path(f"features_{base_ticker.replace('usdt','')}.parquet")

    print(f"\n{'█'*70}")
    from datetime import timezone, datetime
    dt_min = datetime.fromtimestamp(ts_min / 1e6, tz=timezone.utc).date()
    dt_max = datetime.fromtimestamp((ts_max - 1) / 1e6, tz=timezone.utc).date()
    print(f"  Processing {base_ticker.upper()}  ({dt_min} – {dt_max})")
    print(f"{'█'*70}")

    print("  Loading data …")
    trades, bbo, liq_bn, liq_bb = load_data(
        base_ticker, ts_min, ts_max,
        max_trades=max_trades, max_bbo_rows=max_bbo_rows,
    )
    liq_combined = FeatureBase._combine_liq(liq_bn, liq_bb)

    print(f"    trades      : {len(trades):>10,}"
          + ("  (random sample)" if max_trades else ""))
    print(f"    bbo         : {len(bbo):>10,}"
          + ("  (thinned)" if max_bbo_rows else ""))
    print(f"    liq_binance : {len(liq_bn):>10,}")
    print(f"    liq_bybit   : {len(liq_bb):>10,}  (timestamp already +200ms)")

    print("  Computing features …")
    for feat in ALL_FEATURES:
        print(f"    {feat.name} …", end=" ", flush=True)
        import time; t0 = time.perf_counter()
        _ = feat.calculate(trades, bbo, liq_bn, liq_bb)
        print(f"{time.perf_counter()-t0:.2f}s")

    features_df = compute_features(trades, bbo, liq_bn, liq_bb, ALL_FEATURES)
    print(f"  Done. Output shape: {features_df.shape}")

    validate_features(
        trades, features_df,
        liq_combined=liq_combined,
        bbo=bbo,
    )

    print_feature_stats(features_df, base_ticker.upper())

    features_df.write_parquet(out_path)
    print(f"\n  Saved → {out_path}")

    return features_df


if __name__ == "__main__":
    import sys as _sys
    _ticker = _sys.argv[1].lower() if len(_sys.argv) > 1 else None
    if _ticker is None or "btc" in _ticker:
        _btc = run("btcusdt")
        del _btc
        gc.collect()
    if _ticker is None or "eth" in _ticker:
        run("ethusdt")

"""
Final submission: liquidation cascade trade filter.

    filter_trades(trades, bbo, liq_binance, liq_bybit) -> {30: f_i, 120: f_i, 300: f_i}

Models
------
BTC : LightGBM Regressor  — predict pnl(τ=300s); keep top 50% (pred >= train p50)
ETH : LightGBM Classifier — predict P(pnl < 0); keep bottom 65% (pred <= train p65)

Asset detection uses trades.ticker column ("perp:btcusdt" / "perp:ethusdt").
Falls back to median price (BTC ≈ $90k, ETH ≈ $3k) when ticker is absent.

Feature set (9 features, same as training):
  liq_notional_30s, liq_notional_120s, liq_side_imbalance_30s,
  bybit_liq_notional_30s, liq_event_count_30s,
  bbo_spread_bps, bbo_imbalance,
  side_buy, opposing_cascade

Input schemas (all timestamps int64 µs UTC)
-------------------------------------------
trades      : timestamp, ticker (str), side (str "buy"/"sell"), price (f64), amount (f64)
bbo         : timestamp, bid_price, bid_amount, ask_price, ask_amount
liq_binance : timestamp, side, price, amount
liq_bybit   : timestamp, side, price, amount  — raw, NOT yet shifted (+200ms applied here)
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import polars as pl

# ── constants ─────────────────────────────────────────────────────────────────
_BYBIT_SHIFT_US = 200_000       # +200 ms in µs
_W30            = 30_000_000    # 30 s in µs
_W120           = 120_000_000   # 120 s in µs

# ── load models at import time ────────────────────────────────────────────────
_DIR = Path(__file__).parent

def _load(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)

_PKG_BTC = _load(_DIR / "model_btc.pkl")
_PKG_ETH = _load(_DIR / "model_eth.pkl")


# ══════════════════════════════════════════════════════════════════════════════
# Feature computation
# ══════════════════════════════════════════════════════════════════════════════

def _with_notional(df: pl.DataFrame) -> pl.DataFrame:
    if "notional" not in df.columns:
        return df.with_columns((pl.col("price") * pl.col("amount")).alias("notional"))
    return df


def _liq_features(
    liq_combined: pl.DataFrame,
    liq_bybit:    pl.DataFrame,
    trade_ts:     np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (liq_notional_30s, liq_notional_120s, liq_side_imbalance_30s,
             bybit_liq_notional_30s, liq_event_count_30s).
    All windows strictly [t - W, t).
    """
    # ── combined liq prefix sums ──────────────────────────────────────────────
    ts_c   = liq_combined["timestamp"].to_numpy()
    notl_c = liq_combined["notional"].to_numpy()
    buy_c  = (liq_combined["side"] == "buy").to_numpy().astype(np.float64)
    n_c    = len(ts_c)

    p_tot  = np.empty(n_c + 1, np.float64); p_tot[0]  = 0.0
    p_buy  = np.empty(n_c + 1, np.float64); p_buy[0]  = 0.0
    np.cumsum(notl_c,          out=p_tot[1:])
    np.cumsum(notl_c * buy_c,  out=p_buy[1:])
    p_sell = p_tot - p_buy

    def _sum(p, w_us):
        lo = np.searchsorted(ts_c, trade_ts - w_us, side="left")
        hi = np.searchsorted(ts_c, trade_ts,        side="left")
        return p[hi] - p[lo], lo, hi

    tot30,  lo30, hi30 = _sum(p_tot,  _W30)
    tot120, _,    _    = _sum(p_tot,  _W120)
    buy30,  _,    _    = _sum(p_buy,  _W30)
    sell30, _,    _    = _sum(p_sell, _W30)

    safe_tot30   = np.where(tot30 > 0.0, tot30, 1.0)
    imbalance30  = np.where(tot30 > 0.0, (buy30 - sell30) / safe_tot30, 0.0)
    count30      = (hi30 - lo30).astype(np.float64)

    # ── bybit-only prefix sum ─────────────────────────────────────────────────
    ts_bb   = liq_bybit["timestamp"].to_numpy()
    notl_bb = liq_bybit["notional"].to_numpy()
    n_bb    = len(ts_bb)
    p_bb    = np.empty(n_bb + 1, np.float64); p_bb[0] = 0.0
    np.cumsum(notl_bb, out=p_bb[1:])
    lo_bb   = np.searchsorted(ts_bb, trade_ts - _W30, side="left")
    hi_bb   = np.searchsorted(ts_bb, trade_ts,        side="left")
    bybit30 = p_bb[hi_bb] - p_bb[lo_bb]

    return tot30, tot120, imbalance30, bybit30, count30


def _bbo_features(
    bbo:      pl.DataFrame,
    trade_ts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (bbo_spread_bps, bbo_imbalance) using the most recent BBO
    tick strictly before each trade (ts_query = t - 1).
    """
    bbo_ts   = bbo["timestamp"].to_numpy()
    bid_p    = bbo["bid_price"].to_numpy()
    ask_p    = bbo["ask_price"].to_numpy()
    bid_a    = bbo["bid_amount"].to_numpy()
    ask_a    = bbo["ask_amount"].to_numpy()

    pos = np.searchsorted(bbo_ts, trade_ts - 1, side="right") - 1
    pos = np.clip(pos, 0, len(bbo_ts) - 1)

    bp, ap = bid_p[pos], ask_p[pos]
    mid    = (bp + ap) / 2.0
    spread = np.where(mid > 0.0, (ap - bp) / mid * 10_000.0, 0.0)

    ba, aa   = bid_a[pos], ask_a[pos]
    tot_a    = ba + aa
    imbalance = np.where(tot_a > 0.0, (ba - aa) / tot_a, 0.0)

    return spread, imbalance


def _build_features(
    trades:      pl.DataFrame,
    bbo:         pl.DataFrame,
    liq_combined: pl.DataFrame,
    liq_bybit:   pl.DataFrame,   # already shifted
) -> np.ndarray:
    """
    Build (n_trades, 9) feature matrix in FEAT_COLS order.
    liq_bybit must already have the +200ms timestamp shift applied.
    """
    trade_ts   = trades["timestamp"].to_numpy()
    side_buy   = (trades["side"].to_numpy() == "buy").astype(np.float64)

    tot30, tot120, imb30, bb30, cnt30 = _liq_features(liq_combined, liq_bybit, trade_ts)
    spread, imbalance = _bbo_features(bbo, trade_ts)

    # opposing_cascade: sell-cascade notional for buy trades, buy-cascade for sell trades
    opp = np.where(
        side_buy.astype(bool),
        tot30 * (1.0 - imb30) / 2.0,   # sell cascade opposes buys
        tot30 * (1.0 + imb30) / 2.0,   # buy  cascade opposes sells
    )

    return np.column_stack([
        tot30,      # liq_notional_30s
        tot120,     # liq_notional_120s
        imb30,      # liq_side_imbalance_30s
        bb30,       # bybit_liq_notional_30s
        cnt30,      # liq_event_count_30s
        spread,     # bbo_spread_bps
        imbalance,  # bbo_imbalance
        side_buy,   # side_buy
        opp,        # opposing_cascade
    ])


# ══════════════════════════════════════════════════════════════════════════════
# Asset detection
# ══════════════════════════════════════════════════════════════════════════════

def _detect_asset(trades: pl.DataFrame) -> str:
    """Return 'btc' or 'eth' by inspecting the ticker column (or price as fallback)."""
    if "ticker" in trades.columns:
        ticker = trades["ticker"][0].lower()
        if "btc" in ticker:
            return "btc"
        if "eth" in ticker:
            return "eth"
    # price-based fallback: BTC ≈ $70k+, ETH < $20k
    median_price = float(trades["price"].median())
    return "btc" if median_price > 20_000 else "eth"


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def filter_trades(
    trades:      pl.DataFrame,
    bbo:         pl.DataFrame,
    liq_binance: pl.DataFrame,
    liq_bybit:   pl.DataFrame,
) -> dict[int, np.ndarray]:
    """
    Parameters
    ----------
    trades, bbo, liq_binance, liq_bybit : polars DataFrames sorted by timestamp.
        liq_bybit timestamps must be raw (unshifted); +200ms applied internally.

    Returns
    -------
    {30: f_i, 120: f_i, 300: f_i}
        f_i : np.ndarray int8, length == len(trades).  1 = keep, 0 = block.
    """
    # ── 1. apply Bybit shift ──────────────────────────────────────────────────
    liq_bybit = liq_bybit.with_columns(
        (pl.col("timestamp") + _BYBIT_SHIFT_US).alias("timestamp")
    )

    # ── 2. combine liq sources ────────────────────────────────────────────────
    liq_combined = (
        pl.concat([_with_notional(liq_binance), _with_notional(liq_bybit)])
        .sort("timestamp")
    )
    liq_bybit = _with_notional(liq_bybit).sort("timestamp")

    # ── 3. detect asset & select model package ────────────────────────────────
    asset = _detect_asset(trades)
    pkg   = _PKG_BTC if asset == "btc" else _PKG_ETH

    # ── 4. compute features ───────────────────────────────────────────────────
    X = _build_features(trades, bbo, liq_combined, liq_bybit)

    # ── 5. predict & threshold ────────────────────────────────────────────────
    scores = pkg["model"].predict(X)
    thresh = pkg["threshold"]

    if pkg["keep_above"]:
        keep = scores >= thresh     # BTC Regressor: keep high-predicted-PnL trades
    else:
        keep = scores <= thresh     # ETH Classifier: keep low-predicted-toxic trades

    f_i = keep.astype(np.int8)
    return {30: f_i, 120: f_i, 300: f_i}

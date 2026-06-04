"""
Smoke + sanity tests for submission.filter_trades().

Loads a 10,000-trade sample of real val data for both BTC and ETH,
calls filter_trades(), and checks:
  - return type and keys {30, 120, 300}
  - array dtype == int8, shape == (n_trades,)
  - all values in {0, 1}
  - filter rate (blocked %) per τ and asset
  - daily turnover of kept trades >= $500k constraint
"""

from __future__ import annotations

import sys
import numpy as np
import polars as pl
from pathlib import Path

from submission import filter_trades

DATA       = Path("data")
VAL_START  = 1_769_817_600_000_000   # 2026-02-01 00:00 UTC µs
VAL_END    = 1_772_582_400_000_000   # 2026-03-01 00:00 UTC µs
N_TRADES   = 10_000
TV_MIN_DAY = 500_000.0              # $500k/day turnover constraint

PASS = "PASS"
FAIL = "FAIL"


def _load(folder: str, ticker: str, max_rows: int = N_TRADES) -> tuple[pl.DataFrame, int]:
    """
    Step-sample a parquet file to at most max_rows rows within the val window.
    Returns (dataframe, full_row_count) so callers can scale turnover estimates.
    """
    lf = (
        pl.scan_parquet(DATA / folder / f"{ticker}.parquet")
        .filter(
            (pl.col("timestamp") >= VAL_START) &
            (pl.col("timestamp") < VAL_END)
        )
    )
    n = lf.select(pl.len()).collect().item()
    if n > max_rows:
        lf = lf.gather_every(n // max_rows)
    return lf.collect().sort("timestamp"), n


def _check(label: str, condition: bool) -> bool:
    status = PASS if condition else FAIL
    print(f"  [{status}] {label}")
    return condition


def _run_asset(base: str, perp: str, bybit_ticker: str) -> bool:
    print(f"\n{'━'*60}")
    print(f"  Asset: {base}/USDT Perp")
    print(f"{'━'*60}")

    # ── load data ─────────────────────────────────────────────────────────────
    print("\nLoading data …")
    trades,  n_trades_full = _load("binance_trades",       perp,         max_rows=N_TRADES)
    bbo,     _             = _load("binance_booktickers",  perp,         max_rows=50_000)
    liq_bn,  _             = _load("binance_liquidations", perp,         max_rows=999_999)
    liq_bb,  _             = _load("bybit_liquidations",   bybit_ticker, max_rows=999_999)

    # Scale factor: sample covers 1/scale_factor of the full val population
    scale_factor = n_trades_full / len(trades)

    print(f"  trades      : {len(trades):>7,}  (full val = {n_trades_full:,}, "
          f"scale ×{scale_factor:.0f})")
    print(f"  bbo         : {len(bbo):>7,}")
    print(f"  liq_binance : {len(liq_bn):>7,}")
    print(f"  liq_bybit   : {len(liq_bb):>7,}")

    # ── call filter_trades ────────────────────────────────────────────────────
    print("\nCalling filter_trades() …")
    result = filter_trades(trades, bbo, liq_bn, liq_bb)

    # ── turnover helpers (sample-level; scaled to full population later) ─────
    notional     = (trades["price"] * trades["amount"]).to_numpy()
    val_days     = (trades["timestamp"].max() - trades["timestamp"].min()) / 86_400_000_000
    val_days     = max(val_days, 1.0)
    total_tv_day = notional.sum() / val_days   # unscaled sample TV/day

    all_ok = True

    # ── structural checks ─────────────────────────────────────────────────────
    print("\nStructural checks:")
    all_ok &= _check("return type is dict",               isinstance(result, dict))
    all_ok &= _check("keys == {30, 120, 300}",            set(result.keys()) == {30, 120, 300})

    for tau, f_i in result.items():
        all_ok &= _check(f"τ={tau}: dtype == int8",       f_i.dtype == np.int8)
        all_ok &= _check(f"τ={tau}: shape == ({len(trades)},)",
                          f_i.shape == (len(trades),))
        all_ok &= _check(f"τ={tau}: all values in {{0, 1}}",
                          set(np.unique(f_i)).issubset({0, 1}))

    # ── filter rates ──────────────────────────────────────────────────────────
    print("\nFilter rates (blocked %):")
    print(f"  {'τ':>6}  {'kept':>8}  {'blocked':>8}  {'n_kept':>8}  {'n_blocked':>10}")
    print(f"  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*10}")

    # Verify all τ arrays are identical (same mask applied to all horizons)
    arrays = [result[tau] for tau in [30, 120, 300]]
    all_ok &= _check("all τ arrays are identical",
                      all(np.array_equal(arrays[0], a) for a in arrays[1:]))

    for tau, f_i in sorted(result.items()):
        kept    = int(f_i.sum())
        blocked = len(f_i) - kept
        print(f"  {tau:>6}  {kept/len(f_i)*100:>7.2f}%  "
              f"{blocked/len(f_i)*100:>7.2f}%  {kept:>8,}  {blocked:>10,}")

    # ── turnover checks ───────────────────────────────────────────────────────
    # Turnover is scaled up by the sampling factor to estimate full-population TV.
    print(f"\nTurnover (val period ≈ {val_days:.1f} days, scale ×{scale_factor:.0f}):")
    print(f"  Total daily TV   : ${total_tv_day * scale_factor/1e6:>8,.2f}M  "
          f"(sample: ${total_tv_day/1e3:.1f}k/day)")

    f_i = result[30]
    kept_mask        = f_i == 1
    kept_tv_day_raw  = notional[kept_mask].sum() / val_days
    kept_tv_day_est  = kept_tv_day_raw * scale_factor
    all_ok &= _check(
        f"estimated kept daily TV ${kept_tv_day_est/1e6:.2f}M >= ${TV_MIN_DAY/1e3:.0f}k",
        kept_tv_day_est >= TV_MIN_DAY,
    )
    print(f"  Kept daily TV    : ${kept_tv_day_est/1e6:>8,.2f}M  "
          f"(sample: ${kept_tv_day_raw/1e3:.1f}k/day)")
    print(f"  Constraint       : ${TV_MIN_DAY/1e3:>8,.0f}k/day")

    # ── side breakdown ────────────────────────────────────────────────────────
    print("\nKept trades by side:")
    sides = trades["side"].to_numpy()
    for side in ["buy", "sell"]:
        mask = (sides == side) & (f_i == 1)
        n_side_kept  = mask.sum()
        n_side_total = (sides == side).sum()
        print(f"  {side:>6}: {n_side_kept:,} / {n_side_total:,} kept "
              f"({n_side_kept/max(n_side_total,1)*100:.1f}%)")

    return all_ok


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  filter_trades() smoke test")
    print("=" * 60)

    results = {}
    for base, perp, bybit_ticker in [
        ("BTC", "perp_btcusdt", "btcusdt"),
        ("ETH", "perp_ethusdt", "ethusdt"),
    ]:
        results[base] = _run_asset(base, perp, bybit_ticker)

    print(f"\n{'═'*60}")
    print("  Summary")
    print(f"{'═'*60}")
    all_passed = True
    for asset, ok in results.items():
        status = PASS if ok else FAIL
        print(f"  [{status}] {asset}")
        all_passed &= ok

    print(f"{'═'*60}")
    if all_passed:
        print("  All tests PASSED")
        sys.exit(0)
    else:
        print("  Some tests FAILED")
        sys.exit(1)

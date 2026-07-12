# Liquidation Signal — EDA & Hawkes Modeling

Exploratory analysis and liquidation cascade modeling for a maker trade-filtering task on Binance perpetuals (`perp:btcusdt`, `perp:ethusdt`).

**Period:** 2025-12-01 → 2026-02-28 (90 days)  
**Splits:** train Dec–Jan, validation Feb (see `description.md` for scoring rules)

## Data

| Source | Files |
|--------|-------|
| Binance | trades, BBO, liquidations |
| Bybit | liquidations (+200 ms lag when aligned with Binance) |

All timestamps are int64 microseconds (UTC).

## Work completed

### 1. Exploratory data analysis (`eda.ipynb`)

- **Inventory** — parquet metadata scan across 4 sources × 2 symbols
- **Data quality** — NaNs, empty books, time gaps, duplicate timestamps; data is usable without imputation
- **Markout baseline** — maker PnL at τ ∈ {30s, 120s, 300s} over ~1.1B trades (streaming)
- **Liquidations** — volume profiles, time clustering, cascade detection
- **Turnover constraint** — minimum kept share for the $500k/day floor

Reusable helpers: `eda_helpers.py`, batch scripts `eda_fast.py` / `eda_analysis.py`.

### 2. Hawkes process modeling

- **`hawkes_liquidations.ipynb`** + **`hawkes_liquidations.py`** — univariate exponential Hawkes (MLE), intensity λ(t), train/val splits
- **`hawkes_liquidations_tick.ipynb`** — `tick` library fits, bivariate Binance×Bybit model, out-of-sample evaluation

Results saved under `hawkes_output/`.

### 3. Visualizations (`plot.ipynb`)

Interactive charts for markout, intraday patterns, and liquidation events.

## Key findings

| Topic | Result |
|-------|--------|
| Data quality | No NaNs or empty order books; duplicate trade timestamps are expected (multiple fills per μs) |
| Markout (combined) | ~−0.06 bps @ 30s, +0.02 bps @ 120s, +0.08 bps @ 300s (weighted, incl. 0.5 bps rebate) |
| Turnover | ~$24B/day clipped turnover → uniform kept share ≥ ~0.002% satisfies $500k/day |
| Liquidation clustering | Hawkes strongly preferred over Poisson on log-likelihood; branching ratio ≈ 0.85, half-life ≈ 0.3 s |
| OOS (Feb val) | Hawkes captures event timing (+1…+4 nats/event vs Poisson) but under-predicts activity level (~−40%) when regimes shift |

## Layout

```
eda.ipynb                  # main EDA notebook
eda_helpers.py             # shared loaders, markout, turnover
eda_fast.py / eda_analysis.py
hawkes_liquidations.ipynb  # scipy MLE Hawkes
hawkes_liquidations.py
hawkes_liquidations_tick.ipynb
plot.ipynb
hawkes_output/             # fitted model summaries (JSON)
data/                      # parquet datasets
description.md             # task specification (RU)
```

## Running

```bash
# fast turnover + quality + markout (writes eda_results.json)
python eda_fast.py

# open notebooks from repo root so data/ resolves correctly
jupyter notebook eda.ipynb
```

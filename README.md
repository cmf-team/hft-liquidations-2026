# CMF HFT Liquidations

## Structure
Everything should be committed in folders that are named according to the convention:
```
task_{task number}_{task name}_{team name}  # e.g. task_1_eda_team_griffin 
```

---

# HFT Liquidation Filter — BTC/ETH Perp

Toxic-flow filter for Binance BTC and ETH perpetual futures maker trades, using liquidation cascade signals from Binance and Bybit.

## Problem

Given 3 months of Binance trades, BBO, and liquidations (+ Bybit liquidations), build a binary filter `f_i(τ) ∈ {0, 1}` that removes trades with adverse maker PnL at horizons τ ∈ {30, 120, 300}s. Metric: `Score(τ) = wAvgPnL(kept) − wAvgPnL(all)`, with a constraint of ≥ $500k/day kept turnover.

## Approach

**Features (9)**
- Liquidation notional in 30s / 120s windows (combined Binance + Bybit, Bybit +200ms shifted)
- Liquidation side imbalance 30s (buy vs sell cascade)
- Bybit-only liquidation notional 30s
- Liquidation event count 30s
- BBO spread (bps) and book imbalance
- Trade side (buy/sell)
- Opposing cascade notional — the mechanistic core signal

**Models**
| Asset | Type | Keep rule | Val Score |
|-------|------|-----------|-----------|
| BTC | LightGBM Regressor (predict pnl) | top 50% by predicted PnL | +0.54 bps |
| ETH | LightGBM Classifier (predict P(toxic)) | bottom 65% by predicted P(toxic) | +1.03 bps |

Train: Dec 2025 – Jan 2026 (~3M trades each, daily chunks of 50k).  
Validate: Feb 2026.

## Files

| File | Purpose |
|------|---------|
| `submission.py` | **Entry point** — `filter_trades(trades, bbo, liq_binance, liq_bybit)` |
| `model_btc.pkl` | Trained BTC LightGBM Regressor |
| `model_eth.pkl` | Trained ETH LightGBM Classifier |
| `features.py` | Feature computation library (12 feature classes) |
| `train_models_full.py` | Full-dataset retraining via daily chunks |
| `train_models.py` | Sampled baseline training (faster, for experimentation) |
| `test_submission.py` | Smoke tests: shape, dtype, filter rate, turnover constraint |
| `ml_filter.py` | Exploration: model comparison, sweep over feature sets |
| `filter.py` / `filter_asym.py` / `filter_zscore.py` | Earlier rule-based approaches |
| `eda.py` | Exploratory data analysis |
| `requirements.txt` | Python dependencies |

## Usage

```bash
pip install -r requirements.txt

# Retrain models on full dataset
python train_models_full.py

# Run smoke tests
python test_submission.py
```

## API

```python
import polars as pl
from submission import filter_trades

result = filter_trades(trades, bbo, liq_binance, liq_bybit)
# result: {30: np.ndarray[int8], 120: np.ndarray[int8], 300: np.ndarray[int8]}
# 1 = block trade, 0 = keep trade
```

Asset is detected automatically from the `ticker` column (`perp:btcusdt` / `perp:ethusdt`), with a price-based fallback.

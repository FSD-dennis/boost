# SPY 10-Day Return Forecasting: LSTM vs XGBoost

## 1) Setup (do this first)

### Prerequisites
- Python 3.12
- `pip` available in shell

### Create and activate virtual environment
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 2) Run a small smoke example first (low resource)

This validates the full pipeline with a short recent date range and tiny model sizes.

Create local cached data first (deterministic synthetic sample for smoke only):

```bash
python -m scripts.bootstrap_smoke_cache
```

Then run the smoke pipeline:

```bash
python -m scripts.smoke_run
```

Expected smoke outputs:
- `outputs/smoke/metrics/summary.json`
- `outputs/smoke/plots/pred_vs_actual.png`
- `outputs/smoke/models/`

## 3) Run full experiment (2005-2025)

```bash
python -m scripts.train_full
python -m scripts.evaluate_and_report
```

Expected full outputs:
- `outputs/full/models/` (saved LSTM/XGBoost models)
- `outputs/full/metrics/` (overall and by-regime metrics)
- `outputs/full/plots/` (comparison visualizations)
- `outputs/full/predictions/` (test predictions)

## 4) Project goals and safeguards

- Modular production-style Python package (not single script)
- Cache-first data loading (`data/cache/*.parquet`) to reduce network and compute
- Strict chronological splits (no random shuffling)
- No time-series leakage (target and features aligned with forward horizon)
- Missing-value handling before modeling
- Reproducible seeds across Python, NumPy, PyTorch, and XGBoost
- Saved artifacts for models, metrics, predictions, and plots

## 5) High-level pipeline

1. Load SPY data from local cache first; fetch only if cache is missing.
2. Build leakage-safe features and 10-day forward return target.
3. Split chronologically into train/validation/test by date.
4. Fit preprocessing on train only, transform val/test with frozen scaler.
5. Train XGBoost and LSTM.
6. Evaluate overall and across market regimes.
7. Save plots and artifacts.

## 6) Repository layout

```text
.
├── README.md
├── requirements.txt
├── configs/
├── scripts/
├── src/spy_forecast/
├── tests/
├── data/
└── outputs/
```

## 7) Notes on data paths and privacy

The code uses `pathlib.Path` utilities rooted at the project directory. No hardcoded absolute user directory paths are used in runtime code.

For smoke runs, cached data is consumed first from `data/cache/spy_2021_2023.parquet`. If you later want true market data, remove the cache file and rerun with network access.

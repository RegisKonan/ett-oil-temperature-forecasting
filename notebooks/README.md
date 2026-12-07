# Notebooks — deep learning and foundation model

Two Python notebooks that add neural models to the comparison started in [`../R/ETT_forecasting.Rmd`](../R/ETT_forecasting.Rmd). They use **the same split, forecast origins, horizons (1, 24, 168 h) and metrics**, so every result is directly comparable.

**Run order:** R Markdown first (it downloads the data and creates `results/comparison.csv`), then `ETT_lstm.ipynb`, then `ETT_chronos.ipynb`, then `python analysis/final_evaluation.py`.

## `ETT_lstm.ipynb` — LSTM

| Section | What it does |
|---|---|
| 1. Data and forecast origins | Same protocol as the R Markdown |
| 2. Training samples | Sliding windows: the last 168 h (oil temperature relative to its last value + hour of day as sine/cosine) are used to predict the next 168 changes at once (multi-output) |
| 3. Model | 2-layer LSTM (64 hidden units, dropout 0.1) followed by a linear layer |
| 4. Training and evaluation | Adam, early stopping on validation; then retrained on train + validation for the test. Three seeds, averaged into an ensemble |
| 5. Comparison | Adds the LSTM to `results/comparison.csv` and plots RMSE vs horizon |

Outputs: `results/lstm.csv`, `results/lstm_rmse_by_h.csv`, `results/forecasts/lstm.npz` (per-origin forecasts of the ensemble and of each seed, and 1-h forecasts at every hour). Runs on CPU (about 1 h on 2 cores).

## `ETT_chronos.ipynb` — Chronos-2 (zero-shot)

| Section | What it does |
|---|---|
| 1. Data and forecast origins | Same protocol |
| 2. Model | Loads the pretrained `amazon/chronos-2` model; no training on ETTh1 |
| 3. Forecasts | Probabilistic forecasts from each origin with 2,048 h of context; a variant also receives the six load variables as covariates |
| 4. Prediction intervals | 80 % intervals (quantiles 0.1 and 0.9) |
| 5. Comparison | Final table and RMSE-vs-horizon plot for all models |

Outputs: `results/chronos.csv`, `results/chronos_rmse_by_h.csv`, `results/forecasts/chronos.npz` (per-origin quantile forecasts), updated `results/comparison.csv`. The model weights are downloaded from Hugging Face on first run.

> **Caveat:** ETT is not among the real datasets listed for Chronos-2 pretraining, but its authors report partial overlap with the training portions of some GIFT-Eval datasets, and GIFT-Eval includes ETT. Exposure to ETTh1 can therefore not be ruled out, and the test score may be optimistic.
>
> **Selection:** two Chronos-2 variants are run (univariate, and with the six past loads). The variant with the lowest mean validation RMSE (with loads) is the one reported as selected; the univariate variant is shown for discussion only.

## Setup

```bash
python3.12 -m venv .venv_ETT
source .venv_ETT/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run these from the project root. The notebooks find `Data/` and `results/` whether they are started from the root or from `notebooks/`.

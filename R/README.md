# R — classical models and machine learning

`ETT_forecasting.Rmd` is the **first step** of the project. It downloads the data, explores the series and evaluates every non-neural model. The two notebooks in [`../notebooks`](../notebooks) reuse exactly the same split, forecast origins and metrics.

## Contents

| Section | What it does |
|---|---|
| 1. Data | Downloads `ETTh1.csv` into `Data/` (first run only) and makes the chronological split: 12 months train / 4 validation / 4 test |
| 2. Exploratory analysis | Plots, STL decomposition, stationarity tests (KPSS, ADF), ACF / PACF |
| 3. Baselines | Persistence, daily and weekly seasonal naive, 24 h moving average |
| 4. SARIMA | Order selection, residual diagnostics, rolling-origin evaluation, error vs horizon, prediction intervals, weekly Fourier terms |
| 5. Sliding-window regression | Linear regression and XGBoost on lagged values; absolute vs relative (differenced) features; feature importance |
| 6. Next steps | Links to the LSTM and Chronos-2 notebooks |

## Evaluation protocol

- Forecasts are made from many **rolling origins** in the validation and test periods, at horizons 1 to 168 h.
- Models are **chosen on validation** and evaluated **once on test**.
- Metrics: RMSE and MAE in °C.
- XGBoost uses random row / column subsampling, so a seed is fixed (`set.seed(2024 + h)`) to make the results reproducible.

## Outputs

Written to [`../results`](../results):

| File | Content |
|---|---|
| `baselines_all_hours.csv` | Simple references scored at **every hour** of validation / test (the model comparison uses the daily 23:00 origins instead; see `comparison.csv`) |
| `sarima.csv` | SARIMA (with and without weekly Fourier terms) |
| `ml.csv` | Linear regression and XGBoost |
| `comparison.csv` | All the above in one table, on the daily forecast origins (the notebooks append their own models to it) |
| `forecasts/sarima_*.csv` | Per-origin forecasts of the selected SARIMA, and its 1-h forecasts at every hour (used by `analysis/final_evaluation.py`) |

## How to run

```r
install.packages(c("forecast", "tseries", "xgboost", "knitr", "rmarkdown"))
```

Then open `ETT_forecasting.Rmd` in RStudio and click **Knit** (about 5 minutes; tested with R 4.4.3, forecast 9.0.2, tseries 0.10-63, xgboost 3.4.2.1). The SARIMA fit is slow the first time; it is cached afterwards.

The document runs from the **project root** (set in the `setup` chunk), so `Data/` and `results/` stay at the top level. If you run chunks one by one instead of knitting, first set the working directory to the project root:

```r
setwd("path/to/ett-oil-temperature-forecasting")
```

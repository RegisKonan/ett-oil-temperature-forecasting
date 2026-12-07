# Forecasting transformer oil temperature (ETTh1)

**Authors:** Regis Konan Marcel Djaha ([rdjaha001@ehu.eus](mailto:rdjaha001@ehu.eus), [GitHub](https://github.com/Regiskonan)) and Ilias Charchaoui ([cilias001@ehu.eus](mailto:cilias001@ehu.eus))  
Master KISA, University of the Basque Country (UPV/EHU)

**Do deep learning and foundation models beat classical methods for forecasting the oil temperature (OT) of a power transformer, and at which horizon does the gain appear?**

This project compares classical statistical models, machine learning, an LSTM and a pretrained foundation model (Chronos-2) on the ETTh1 dataset at horizons of 1 h, 24 h and 168 h (one week). It was carried out for the course *Introduction to Time Series Data Analysis* (Master KISA, UPV/EHU).

![Test RMSE by horizon](figures/rmse_by_horizon.png)

## Data

ETTh1 (Electricity Transformer Temperature, hourly; July 2016 – June 2018) from [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset), introduced by Zhou et al., *Informer* (AAAI 2021). A copy of the original file is included in [`Data/ETTh1.csv`](Data/ETTh1.csv) (unmodified, redistributed under the dataset's [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/) licence; see [`Data/README.md`](Data/README.md)). If it is missing, `R/ETT_forecasting.Rmd` downloads it again. Run the R Markdown first, then the notebooks.

Temporal split: train / validation / test in chronological order (standard 12 / 4 / 4 months). Models are selected on validation and evaluated once on test with a rolling origin.

![ETTh1 series and split](figures/series_split.png)

## Repository structure

```
├── R/                        # see R/README.md
│   └── ETT_forecasting.Rmd     # EDA, baselines, SARIMA, sliding-window regression
├── notebooks/                # see notebooks/README.md
│   ├── ETT_lstm.ipynb          # LSTM (PyTorch)
│   └── ETT_chronos.ipynb       # Chronos-2 zero-shot + final comparison
├── analysis/
│   ├── final_evaluation.py     # selection on validation, paired bootstrap tests, all-hours 1-h check
│   └── plot_rmse_horizon.py    # figure of test RMSE vs horizon
├── Data/                       # ETTh1.csv (original dataset)
├── results/                    # RMSE / MAE tables (CSV) and per-origin forecasts (results/forecasts/)
├── figures/                    # figures used in this README
├── AUDIT_REPORT.md             # technical audit: issues found and corrections
├── requirements.txt
└── README.md
```

## Methods

| File | Content |
|---|---|
| `R/ETT_forecasting.Rmd` (R) | Exploratory analysis, stationarity tests, baselines (persistence, seasonal naive, moving average), SARIMA(1,1,1)(1,0,1)[24], weekly Fourier terms, sliding-window regression (linear regression, XGBoost; absolute vs relative features) |
| `notebooks/ETT_lstm.ipynb` (Python) | LSTM (PyTorch) with early stopping, retrained on train + validation, ensemble of 3 seeds |
| `notebooks/ETT_chronos.ipynb` (Python) | Chronos-2 zero-shot forecasts (univariate and with past loads) and final comparison |
| `analysis/final_evaluation.py` | Final table with the variant of each model family selected on validation, paired block-bootstrap tests, 1-h errors at every hour |
| `results/` | RMSE / MAE tables for every model, horizon and set (`comparison.csv` gathers them; `final_table.csv` marks the selected variants) |

**Model selection.** Within each model family, the variant with the lowest mean validation RMSE over h = 1, 24 and 168 is selected (the rule the R Markdown already used for SARIMA). The test set is never used for selection.

## Main results (test RMSE, °C, 114 daily origins)

| Model (variant selected on validation) | 1 h | 24 h | 168 h |
|---|---|---|---|
| Persistence | 0.470 | 1.863 | 3.066 |
| SARIMA(1,1,1)(1,0,1)[24] | **0.468** | 1.796 | **2.573** |
| Linear regression (no loads) | 0.506 | 1.863 | 3.221 |
| XGBoost (relative features, no loads) | 0.487 | 1.868 | 2.907 |
| LSTM (3-seed ensemble) | 0.488 | 1.765 | **2.573** |
| Chronos-2 (zero-shot, with loads) | 0.511 | **1.756** | 2.581 |
| *Chronos-2 (zero-shot, univariate), not selected* | *0.536* | *1.766* | *2.388* |

- **1 h:** persistence and SARIMA are equivalent at the 23:00 origins; scored at every hour, SARIMA is 5–6 % better than persistence (`results/h1_all_hours.csv`).
- **24 h:** SARIMA, LSTM and Chronos-2 lie within 0.04 °C; no difference is significant (`results/paired_tests.csv`).
- **168 h:** SARIMA, the LSTM (both 2.573) and the selected Chronos-2 (2.581) tie, and beat persistence by 16 % (significant). The univariate Chronos-2 is lower (2.388), but the difference with SARIMA is not significant (−0.19 °C, 95 % CI [−0.42, 0.00]) and this variant was worse than SARIMA on validation, so it is not the selected one.
- **Chronos-2 at 1 h:** significantly worse than SARIMA (+0.04 °C, CI [0.01, 0.09]).
- **Robustness:** re-running the LSTM with the same seeds on another computer changes the one-week RMSE by up to 0.08 °C (the earlier run gave 0.511 / 1.776 / 2.651). Re-running Chronos-2 reproduces its scores exactly.
- **Caveat:** ETT is not among the real datasets listed for Chronos-2 pretraining, but the Chronos-2 authors report partial overlap with the training portions of some GIFT-Eval datasets, and GIFT-Eval includes ETT. Exposure cannot be ruled out, so the Chronos-2 scores may be optimistic.

## Reproduce

Run order: `R/ETT_forecasting.Rmd` → `notebooks/ETT_lstm.ipynb` → `notebooks/ETT_chronos.ipynb` → `python analysis/final_evaluation.py` → `python analysis/plot_rmse_horizon.py`.

**R** (≥ 4.3; tested with R 4.4.3, forecast 9.0.2, tseries 0.10-63, xgboost 3.4.2.1): `install.packages(c("forecast", "tseries", "xgboost", "knitr", "rmarkdown"))`, then knit `R/ETT_forecasting.Rmd` (about 5 minutes; it runs from the project root, so `Data/` and `results/` stay at the top level).

**Python** (3.12):

```bash
python3.12 -m venv .venv_ETT
source .venv_ETT/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

The Chronos-2 notebook downloads the model weights from Hugging Face on its first run. The LSTM is trained on CPU; its results vary slightly between computers even with fixed seeds (see `AUDIT_REPORT.md`).

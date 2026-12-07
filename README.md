# Forecasting transformer oil temperature (ETTh1)

**Authors:** Regis Konan Marcel Djaha ([rdjaha001@ehu.eus](mailto:rdjaha001@ikasle.ehu.eus), [GitHub](https://github.com/Regiskonan)) and Ilias Charchaoui ([cilias001@ehu.eus](mailto:cilias001@ikasle.ehu.eus))  
Master KISA, University of the Basque Country (UPV/EHU)

**Do deep learning and foundation models beat classical methods for forecasting the oil temperature (OT) of a power transformer, and at which horizon does the gain appear?**

This project compares classical statistical models, machine learning, an LSTM and a pretrained foundation model (Chronos-2) on the ETTh1 dataset at horizons of 1 h, 24 h and 168 h (one week). It was carried out for the course *Introduction to Time Series Data Analysis* (Master KISA, UPV/EHU).

![Test RMSE of the selected models at 1 h, 24 h and one week](figures/test_rmse_bars.png)

## Data

ETTh1 (Electricity Transformer Temperature, hourly; July 2016 – June 2018) from [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset), introduced by Zhou et al., *Informer* (AAAI 2021). A copy of the original file is included in [`Data/ETTh1.csv`](Data/ETTh1.csv) (unmodified, redistributed under the dataset's [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/) licence; see [`Data/README.md`](Data/README.md)). If it is missing, `R/ETT_forecasting.Rmd` downloads it again.

Temporal split: train / validation / test in chronological order (standard 12 / 4 / 4 months). All models forecast the next 168 h from the same 114 daily origins (23:00) in each period. Within each model family, the variant with the lowest mean validation RMSE is selected; the test set is used only once, for the final evaluation.

![ETTh1 series and split](figures/series_split.png)

## Repository structure

```
├── R/                        # see R/README.md
│   └── ETT_forecasting.Rmd     # EDA, baselines, SARIMA, sliding-window regression
├── notebooks/                # see notebooks/README.md
│   ├── ETT_lstm.ipynb          # LSTM (PyTorch)
│   └── ETT_chronos.ipynb       # Chronos-2 zero-shot
├── analysis/
│   ├── final_evaluation.py     # model selection, paired bootstrap tests, all-hours 1-h check
│   └── plot_rmse_horizon.py    # test RMSE vs horizon figure
├── Data/                       # ETTh1.csv (original dataset)
├── results/                    # RMSE / MAE tables (CSV) and per-origin forecasts (forecasts/)
├── figures/                    # figures used in this README
├── AUDIT_REPORT.md             # issues found in the first version and their corrections
├── requirements.txt
└── README.md
```

## Methods

| File | Content |
|---|---|
| `R/ETT_forecasting.Rmd` (R) | Exploratory analysis, stationarity tests, baselines (persistence, seasonal naive, moving average), SARIMA(1,1,1)(1,0,1)[24], weekly Fourier terms, sliding-window regression (linear regression, XGBoost; absolute vs relative features) |
| `notebooks/ETT_lstm.ipynb` (Python) | LSTM (PyTorch) with early stopping, retrained on train + validation, ensemble of 3 seeds |
| `notebooks/ETT_chronos.ipynb` (Python) | Chronos-2 zero-shot forecasts, univariate and with the six past loads |
| `analysis/final_evaluation.py` (Python) | Selection on validation, moving-block bootstrap tests of RMSE differences, 1-h errors at every hour |
| `results/` | `final_table.csv` (all scores, selected variants marked), `paired_tests.csv` (95 % CIs), `h1_all_hours.csv`, per-model tables |

## Main results (test RMSE, °C, 114 origins)

| Model (variant selected on validation) | 1 h | 24 h | 168 h |
|---|---|---|---|
| Persistence | 0.470 | 1.863 | 3.066 |
| SARIMA(1,1,1)(1,0,1)[24] | **0.468** | 1.796 | **2.573** |
| Linear regression (no loads) | 0.506 | 1.863 | 3.221 |
| XGBoost (relative features, no loads) | 0.487 | 1.868 | 2.907 |
| LSTM (3-seed ensemble) | 0.488 | 1.765 | **2.573** |
| Chronos-2 (zero-shot, with loads) | 0.511 | **1.756** | 2.581 |
| *Chronos-2 (univariate), not selected* | *0.536* | *1.766* | *2.388* |

- **1 h:** persistence and SARIMA are equivalent; Chronos-2 is significantly worse than SARIMA (+0.04 °C, 95 % CI [0.01, 0.09]). Scored at every hour, SARIMA is 5–6 % better than persistence.
- **24 h:** SARIMA, the LSTM and Chronos-2 lie within 0.04 °C; no difference is significant.
- **One week:** SARIMA, the LSTM and the selected Chronos-2 tie, and all beat persistence by about 16 % (significant). The univariate Chronos-2 is lower (2.39), but the difference with SARIMA is not significant (CI [−0.42, 0.00]) and it was worse than SARIMA on validation.
- **Reproducibility:** re-running the LSTM with the same seeds on another computer changes its one-week RMSE by 0.08 °C; re-running Chronos-2 reproduces its scores exactly.
- **Caveat:** Chronos-2 may have seen ETTh1 during pretraining (partial overlap with GIFT-Eval, which includes ETT), so its scores may be optimistic.

**Conclusion:** on ETTh1, neither the LSTM nor Chronos-2 robustly improves on a well-specified SARIMA.

Test RMSE at every horizon (the band spans the three LSTM seeds):

![Test RMSE versus forecast horizon](figures/rmse_by_horizon.png)

## Reproduce

Run order: `R/ETT_forecasting.Rmd` → `notebooks/ETT_lstm.ipynb` → `notebooks/ETT_chronos.ipynb` → `python analysis/final_evaluation.py` → `python analysis/plot_rmse_horizon.py`.

**R** (≥ 4.3): `install.packages(c("forecast", "tseries", "xgboost", "knitr", "rmarkdown"))`, then knit `R/ETT_forecasting.Rmd` (it runs from the project root, so `Data/` and `results/` stay at the top level).

**Python** (3.12):

```bash
python3.12 -m venv .venv_ETT
source .venv_ETT/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

The Chronos-2 notebook downloads the model weights from Hugging Face on its first run.

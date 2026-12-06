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
├── Data/                       # ETTh1.csv (original dataset)
├── results/                    # RMSE / MAE tables (CSV)
├── figures/                    # figures used in this README
├── requirements.txt
└── README.md
```

## Methods

| File | Content |
|---|---|
| `R/ETT_forecasting.Rmd` (R) | Exploratory analysis, stationarity tests, baselines (persistence, seasonal naive, moving average), SARIMA(1,1,1)(1,0,1)[24], weekly Fourier terms, sliding-window regression (linear regression, XGBoost; absolute vs relative features) |
| `notebooks/ETT_lstm.ipynb` (Python) | LSTM (PyTorch) with early stopping, retrained on train + validation, ensemble of 3 seeds |
| `notebooks/ETT_chronos.ipynb` (Python) | Chronos-2 zero-shot forecasts and final comparison |
| `results/` | RMSE / MAE tables for every model, horizon and set (`comparison.csv` gathers them) |

## Main results (test RMSE, °C)

| Model | 1 h | 24 h | 168 h |
|---|---|---|---|
| Persistence | 0.470 | 1.863 | 3.066 |
| SARIMA(1,1,1)(1,0,1)[24] | **0.468** | 1.798 | 2.582 |
| LSTM (3-seed ensemble) | 0.511 | 1.776 | 2.651 |
| Chronos-2 (zero-shot) | 0.536 | **1.766** | **2.388** |

- At 1 h, nothing beats persistence: the series is very smooth hour to hour.
- From 24 h on, SARIMA, the LSTM and Chronos-2 all improve on persistence; Chronos-2 is best at one week.
- Caveat: ETTh1 is public and widely used, so Chronos-2 may have seen it during pretraining (possible leakage).

## Reproduce

**R** (≥ 4.3): `install.packages(c("forecast", "tseries", "xgboost", "knitr", "rmarkdown"))`, then knit `R/ETT_forecasting.Rmd` (it runs from the project root, so `Data/` and `results/` stay at the top level).

**Python** (3.12):

```bash
python3.12 -m venv .venv_ETT
source .venv_ETT/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

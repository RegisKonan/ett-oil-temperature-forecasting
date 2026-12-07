"""Final comparison table and paired tests for the paper.

Run from the project root after the R Markdown and the two notebooks:

    python analysis/final_evaluation.py

Inputs  (written by R/ETT_forecasting.Rmd and the notebooks):
    results/sarima.csv, results/ml.csv, results/lstm.csv, results/chronos.csv
    results/forecasts/sarima_{val,test}.csv, results/forecasts/sarima_h1_all_hours_{val,test}.csv
    results/forecasts/lstm.npz
Outputs:
    results/final_table.csv        RMSE and MAE of every variant, with the variant
                                   selected on validation for each model family
    results/paired_tests.csv       test RMSE differences with 95 % block-bootstrap intervals
    results/h1_all_hours.csv       1-h RMSE over every hour (not only the 23:00 origins)

Selection rule (the one already used for SARIMA in the R Markdown): within each model
family, the variant with the lowest mean validation RMSE over h = 1, 24, 168 is selected.
The test set is never used for selection.
"""
import os

import numpy as np
import pandas as pd

ROOT = ".." if os.path.basename(os.getcwd()) == "analysis" else "."
RES = os.path.join(ROOT, "results")
FC = os.path.join(RES, "forecasts")
N_TRAIN, N_VAL, N_TEST, H = 8640, 2880, 2880, 168
HORIZONS = [1, 24, 168]

y = pd.read_csv(os.path.join(ROOT, "Data", "ETTh1.csv"))["OT"].to_numpy()

# ---------------------------------------------------------------- 1. final table
sar = pd.read_csv(os.path.join(RES, "sarima.csv"))
tables = [sar, pd.read_csv(os.path.join(RES, "ml.csv")),
          pd.read_csv(os.path.join(RES, "lstm.csv")), pd.read_csv(os.path.join(RES, "chronos.csv"))]
allres = pd.concat(tables, ignore_index=True).drop_duplicates(["set", "h", "model"])

BASELINES = {"persistence": "Persistence", "seasonal_naive_d": "Seasonal naive (daily)",
             "seasonal_naive_w": "Seasonal naive (weekly)", "moving_avg_24h": "Moving average (24 h)"}


def family(model):
    if model in BASELINES:
        return BASELINES[model]          # each baseline is its own family (no selection)
    if model.startswith("SARIMA") or model == "auto.arima":
        return "SARIMA"
    if model.startswith("Linear regression"):
        return "Linear regression"
    if model.startswith("XGBoost"):
        return "XGBoost"
    if model.startswith("LSTM"):
        return "LSTM"
    if model.startswith("Chronos"):
        return "Chronos-2"
    raise ValueError(model)


allres["family"] = allres["model"].map(family)
val_mean = (allres[allres["set"] == "validation"].groupby(["family", "model"])["RMSE"].mean()
            .rename("val_mean_RMSE").reset_index())
selected = val_mean.loc[val_mean.groupby("family")["val_mean_RMSE"].idxmin(), "model"]
wide = allres.pivot_table(index=["family", "model"], columns=["set", "h"], values=["RMSE", "MAE"])
wide.columns = [f"{m}_{s}_{h}" for m, s, h in wide.columns]
wide = wide.reset_index().merge(val_mean, on=["family", "model"])
wide["selected_on_validation"] = wide["model"].isin(selected)
cols = ["family", "model", "selected_on_validation", "val_mean_RMSE"] + \
       [f"{m}_{s}_{h}" for s in ["validation", "test"] for m in ["RMSE", "MAE"] for h in HORIZONS]
final = wide[cols].sort_values(["family", "val_mean_RMSE"])
final.to_csv(os.path.join(RES, "final_table.csv"), index=False)
print("Selected on validation:", sorted(selected))
print(final[final["selected_on_validation"]][["model"] + [c for c in cols if c.startswith("RMSE_test")]]
      .round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. paired tests on the test origins
def r_seq(start, end, step):                      # R's seq(), 0-based
    return np.arange(start, end + 1, step) - 1


o_test = r_seq(N_TRAIN + N_VAL, N_TRAIN + N_VAL + N_TEST - H, 24)
truth = np.stack([y[o + 1:o + H + 1] for o in o_test])
fc = {"Persistence": np.repeat(y[o_test][:, None], H, axis=1)}
s = pd.read_csv(os.path.join(FC, "sarima_test.csv"))
assert np.array_equal(s["origin"].to_numpy() - 1, o_test)
fc["SARIMA"] = s.drop(columns="origin").to_numpy()
lstm = np.load(os.path.join(FC, "lstm.npz"))
assert np.array_equal(lstm["origins_test"], o_test)
fc["LSTM"] = lstm["test"]
pairs = [("SARIMA", "Persistence"), ("LSTM", "SARIMA"), ("LSTM", "Persistence")]
chronos_path = os.path.join(FC, "chronos.npz")   # written by ETT_chronos.ipynb (needs Hugging Face access)
if os.path.exists(chronos_path):
    ch = np.load(chronos_path)
    assert np.array_equal(ch["origins_test"], o_test)
    fc["Chronos-2 (with loads)"] = ch["loads_test_q50"]
    fc["Chronos-2 (univariate)"] = ch["univariate_test_q50"]
    pairs += [("Chronos-2 (with loads)", "SARIMA"), ("Chronos-2 (univariate)", "SARIMA")]
else:
    print("results/forecasts/chronos.npz not found: Chronos-2 is left out of the paired tests")


def block_bootstrap_rmse_diff(fa, fb, h, B=10000, block=7, seed=0):
    """RMSE(a) - RMSE(b) at horizon h, with a 95 % moving-block bootstrap interval over origins.
    Blocks of 7 consecutive daily origins keep the dependence between overlapping forecasts."""
    rng = np.random.default_rng(seed)
    ea, eb = (fa[:, h - 1] - truth[:, h - 1]) ** 2, (fb[:, h - 1] - truth[:, h - 1]) ** 2
    n = len(ea)
    starts = np.arange(n - block + 1)
    diffs = np.empty(B)
    for b in range(B):
        idx = np.concatenate([np.arange(st, st + block)
                              for st in rng.choice(starts, int(np.ceil(n / block)))])[:n]
        diffs[b] = np.sqrt(ea[idx].mean()) - np.sqrt(eb[idx].mean())
    return np.sqrt(ea.mean()) - np.sqrt(eb.mean()), *np.percentile(diffs, [2.5, 97.5])


rows = []
for a, b in pairs:
    for h in HORIZONS:
        d, lo, hi = block_bootstrap_rmse_diff(fc[a], fc[b], h)
        rows.append({"comparison": f"{a} - {b}", "h": h, "RMSE_diff": d, "ci_low": lo, "ci_high": hi,
                     "significant": not (lo <= 0 <= hi)})
# spread of the individual LSTM seeds
for k, F in enumerate(lstm["test_seeds"]):
    for h in HORIZONS:
        rows.append({"comparison": f"LSTM seed {k} (RMSE)", "h": h,
                     "RMSE_diff": np.sqrt(np.mean((F[:, h - 1] - truth[:, h - 1]) ** 2)),
                     "ci_low": np.nan, "ci_high": np.nan, "significant": np.nan})
paired = pd.DataFrame(rows)
paired.to_csv(os.path.join(RES, "paired_tests.csv"), index=False)
print(paired.round(3).to_string(index=False))

# ---------------------------------------------------------------- 3. 1-h error at every hour
rows = []
for set_name, idx0 in [("validation", np.arange(N_TRAIN, N_TRAIN + N_VAL)),
                       ("test", np.arange(N_TRAIN + N_VAL, N_TRAIN + N_VAL + N_TEST))]:
    obs = y[idx0]
    short = "val" if set_name == "validation" else "test"
    sa = pd.read_csv(os.path.join(FC, f"sarima_h1_all_hours_{short}.csv"))
    assert np.array_equal(sa["target"].to_numpy() - 1, idx0)
    lt = lstm[f"h1_{short}_all"]
    assert np.array_equal(lstm[f"origins_{short}_all"] + 1, idx0)
    for name, f in [("Persistence", y[idx0 - 1]), ("SARIMA", sa["forecast"].to_numpy()), ("LSTM", lt)]:
        rows.append({"set": set_name, "model": name, "n_targets": len(idx0),
                     "RMSE": np.sqrt(np.mean((obs - f) ** 2)), "MAE": np.mean(np.abs(obs - f))})
h1 = pd.DataFrame(rows)
h1.to_csv(os.path.join(RES, "h1_all_hours.csv"), index=False)
print(h1.round(3).to_string(index=False))

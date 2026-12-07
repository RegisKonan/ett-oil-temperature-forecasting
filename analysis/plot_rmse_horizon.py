"""Test RMSE against forecast horizon (figures/rmse_by_horizon.png, Fig. 3 of the paper).

Run from anywhere after the R Markdown and the two notebooks:  python analysis/plot_rmse_horizon.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H = 168
hs = np.arange(1, H + 1)
y = pd.read_csv(ROOT / "Data" / "ETTh1.csv")["OT"].to_numpy()
o = np.arange(8640 + 2880, 8640 + 2880 + 2880 - H + 1, 24) - 1          # 114 test origins (0-based)
truth = np.stack([y[t + 1:t + H + 1] for t in o])


def curve(F):
    return np.sqrt(((F - truth) ** 2).mean(0))


sar = pd.read_csv(ROOT / "results" / "forecasts" / "sarima_test.csv")
assert (sar["origin"].to_numpy() - 1 == o).all()
lstm = np.load(ROOT / "results" / "forecasts" / "lstm.npz")
assert (lstm["origins_test"] == o).all()
r_pers = curve(np.repeat(y[o][:, None], H, 1))
r_sar = curve(sar.drop(columns="origin").to_numpy())
r_lstm = curve(lstm["test"])
r_seeds = np.stack([curve(F) for F in lstm["test_seeds"]])
chronos_path = ROOT / "results" / "forecasts" / "chronos.npz"   # written by ETT_chronos.ipynb
if chronos_path.exists():
    ch = np.load(chronos_path)
    assert (ch["origins_test"] == o).all()
    chr_u = curve(ch["univariate_test_q50"])
    chr_l = curve(ch["loads_test_q50"])
else:   # older runs: only the univariate curve and three points for the version with loads
    chr_u = pd.read_csv(ROOT / "results" / "chronos_rmse_by_h.csv")["Chronos-2"].to_numpy()
    chr_l = pd.read_csv(ROOT / "results" / "chronos.csv").query(
        "set == 'test' and model == 'Chronos-2 (zero-shot, with loads)'")

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
C = {"pers": "#9a9a9a", "sar": "#111111", "lstm": "#1f6fb4", "chr": "#7b3fa0"}
fig, ax = plt.subplots(figsize=(3.5, 2.5))
ax.plot(hs, r_pers, color=C["pers"], lw=1.0, label="Persistence")
ax.fill_between(hs, r_seeds.min(0), r_seeds.max(0), color=C["lstm"], alpha=0.18, lw=0, label="LSTM seed range")
ax.plot(hs, r_lstm, color=C["lstm"], lw=1.2, label="LSTM (3-seed ensemble)")
ax.plot(hs, chr_u, color=C["chr"], lw=1.0, ls="--", label="Chronos-2 (univariate, not selected)")
if isinstance(chr_l, np.ndarray):
    ax.plot(hs, chr_l, color=C["chr"], lw=1.2, label="Chronos-2 (with loads, selected)")
else:
    ax.plot(chr_l["h"], chr_l["RMSE"], ls="none", marker="D", ms=4, mfc="white", mec=C["chr"], mew=1.2,
            label="Chronos-2 (with loads, selected)")
ax.plot(hs, r_sar, color=C["sar"], lw=1.6, label="SARIMA")
for x in range(24, H, 24):
    ax.axvline(x, color="0.9", lw=0.6, zorder=0)
ax.set_xticks([1, 24, 48, 72, 96, 120, 144, 168])
ax.set_xlim(0, 172)
ax.set_ylim(0, 3.6)
ax.set_xlabel("Forecast horizon (hours)")
ax.set_ylabel("Test RMSE (°C)")
ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2, labelspacing=0.25)
fig.savefig(ROOT / "figures" / "rmse_by_horizon.png")
fig.savefig(ROOT / "figures" / "rmse_by_horizon.pdf")   # vector version for the paper
print("saved figures/rmse_by_horizon.png and .pdf")

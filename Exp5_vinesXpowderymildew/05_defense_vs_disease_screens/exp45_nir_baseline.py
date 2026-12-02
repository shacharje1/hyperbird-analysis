"""NIR (760-880 nm) level of defended vs diseased disks at every scan, and at 0 dpi inside each vine, Exp4 vs Exp5.

Class from BlackBird hyphae at 10 dpi (diseased >= 50 %, defended < 25 %); resistant vines; pixel route of each pipeline.
  fig_nir_levels.png   A: NIR per class over time (Chardonnay grey); B: 0 dpi NIR per vine, defended vs diseased (mean +- SE)
Usage: exp45_nir_baseline.py OUT
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SA = Path("/path/to/analysis")
EXP = {"Exp4": SA / "Exp4_analysis/exp4_pipeline/results", "Exp5": SA / ("Exp5_analysis/exp5_pipeline/" + os.environ.get("EXP5_RESULTS", "results"))}
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; TN = [0, 1, 2, 3, 6]
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)

D = {}
for e, r in EXP.items():
    m = pd.read_csv(r / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    d = pd.read_csv(r / "pixel/indices.csv", dtype={"cond": str}); d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(r / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values; nir = (wl >= 760) & (wl <= 880)
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    N = pd.DataFrame({t: pd.Series(S[S.dpi == t].iloc[:, 4:].values.astype(float)[:, nir].mean(1), index=S[S.dpi == t].id.values) for t in T})
    m = m.join(N)
    m["cls"] = np.where(m.hyphae_10dpi >= 50, "diseased", np.where(m.hyphae_10dpi < 25, "defended", "mid"))
    m.loc[m.group == "Chardonnay", "cls"] = "Chardonnay"
    D[e] = m[m.cls != "mid"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
for e, m in D.items():
    for cls, ls, mk in (("defended", "--", "o"), ("diseased", "-", "o"), ("Chardonnay", ":", "s")):
        x = m[m.cls == cls]; mu, se = x[T].mean().values, x[T].sem().values
        col = INK2 if cls == "Chardonnay" else ECOL[e]
        fc = SURF if cls == "defended" else col
        a1.plot(TN, mu, color=col, ls=ls, lw=1.8, alpha=0.9 if cls != "Chardonnay" else 0.6)
        a1.errorbar(TN, mu, yerr=se, fmt="none", ecolor=col, elinewidth=1)
        a1.scatter(TN, mu, s=30, marker=mk, facecolor=fc, edgecolor=col, lw=1.4, zorder=3)
a1.set_xticks(TN); a1.set_xlabel("dpi"); a1.set_ylabel("NIR reflectance (760–880 nm)"); a1.grid(axis="y", color=GRID, lw=0.6); a1.set_axisbelow(True)
a1.set_title("A · NIR at every scan, resistant vines (Chardonnay grey)", loc="left")
h = [plt.Line2D([], [], color=ECOL[e], lw=2) for e in EXP] + [plt.Line2D([], [], color=INK2, ls="--", marker="o", mfc=SURF), plt.Line2D([], [], color=INK2, ls="-", marker="o"),
     plt.Line2D([], [], color=INK2, ls=":", marker="s", alpha=0.6)]
fig.legend(h, list(EXP) + ["defended", "diseased", "Chardonnay"], fontsize=8.5, loc="upper right", ncol=5, bbox_to_anchor=(0.995, 0.955))

xs = np.arange(len(VINES))
for o, (e, m) in enumerate(D.items()):
    for cls, fc in (("defended", SURF), ("diseased", ECOL[e])):
        mu, se, ns = [], [], []
        for v in VINES:
            x = m[(m.group == v) & (m.cls == cls)]["0 dpi"].dropna(); mu.append(x.mean() if len(x) >= 3 else np.nan); se.append(x.sem()); ns.append(len(x))
        xx = xs + (o - 0.5) * 0.36 + (0.08 if cls == "diseased" else -0.08)
        a2.errorbar(xx, mu, yerr=se, fmt="none", ecolor=ECOL[e], elinewidth=1.2)
        a2.scatter(xx, mu, s=46, facecolor=fc, edgecolor=ECOL[e], lw=1.6, zorder=3)
        for xi, yi, n in zip(xx, mu, ns):
            if not np.isnan(yi): a2.text(xi, 0.316, str(n), ha="center", fontsize=6.8, color=INK2)
a2.text(-0.5, 0.309, "disks:", fontsize=6.8, color=INK2)
a2.set_xticks(xs); a2.set_xticklabels(VINES); a2.set_ylim(0.305, 0.47); a2.grid(axis="y", color=GRID, lw=0.6); a2.set_axisbelow(True)
a2.set_ylabel("NIR at 0 dpi"); a2.set_title("B · NIR at 0 dpi inside each vine (left pair Exp4, right pair Exp5)", loc="left")
fig.suptitle("Defended disks start higher in NIR and stay higher: the gap is there at the first scan, inside every vine, and barely narrows",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.text(0.01, 0.005, "Mean ± SE over disks. Class from BlackBird hyphae at 10 dpi. Panel B: vines with ≥ 3 disks per class; Exp5 SochalKaraKash has only 2 defended disks.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.9)); fig.savefig(out / "fig_nir_levels.png", dpi=160); plt.close(fig)
print("ok")

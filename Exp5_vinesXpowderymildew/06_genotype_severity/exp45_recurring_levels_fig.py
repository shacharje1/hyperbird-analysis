"""Figure (levels, not change from 0 dpi): the patterns that recur across genotypes, high- vs low-severity disks over time, per genotype, both experiments.

Severity index = per-disk slope of BlackBird hyphae % over 1-10 dpi (% per day). High: > 8 %/day; low: < 2 %/day.
Features (from exp45_genotype_findings): dR825 = slope of the NIR plateau at 825 nm; dR555 = slope at 555 nm (green peak side);
PRIn; R715 = red-edge reflectance. Plotted: the value on each dpi, mean +- SE over disks.
SET=same: the four features of fig_recurring_changes; SET=level: the features whose level recurs best across genotypes.
Bottom row: Spearman rho of the change from 0 dpi with the severity index (all disks of the genotype), each feature, each day.
Usage: SET=same|level exp45_recurring_levels_fig.py OUT
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SA = Path("/path/to/analysis/Exp5_analysis")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
src = open(SA / "exp45_genotype_perday.py").read(); src = src[:src.index("rows = []")]
ns = {}; exec(compile(src.replace("out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)", "out = None"), "perday", "exec"), ns)
DATA = {e: ns["load"](r) for e, r in ns["EXP"].items()}
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; TN = [0, 1, 2, 3, 6]
FEATS = {"same": [("dR825", "NIR-plateau slope (dR825)"), ("dR555", "green slope at 555 nm (dR555)"), ("PRIn", "PRIn"), ("R715", "red-edge reflectance (R715)")],
  "level": [("R855", "NIR reflectance (R855)"), ("dR745", "red-edge slope (dR745)"), ("CIgreen", "CIgreen"), ("VOG2", "VOG2")]}
import os; SET = os.environ.get("SET", "same"); FEAT = FEATS[SET]
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash", "Chardonnay"]
SCOL = {"high": "#eb6834", "low": "#2a78d6"}; ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}; ELS = {"Exp4": "-", "Exp5": "--"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 9.5, "legend.frameon": False})

fig, axs = plt.subplots(len(FEAT) + 1, len(VINES), figsize=(19, 17), gridspec_kw={"height_ratios": [1] * len(FEAT) + [0.9]})
for j, v in enumerate(VINES):
    for i, (f, lab) in enumerate(FEAT):
        ax = axs[i, j]
        for e, (m, F) in DATA.items():
            ids = m.index[m.group == v]
            for sv, sel in (("high", m.loc[ids, "rate"] > 8), ("low", m.loc[ids, "rate"] < 2)):
                d = ids[sel.values]
                if len(d) < 3: continue
                mu, se = [], []
                for t in T:
                    x = F[t][f].reindex(d).dropna(); mu.append(x.mean()); se.append(x.sem())
                mu, se = np.array(mu), np.array(se)
                ax.plot(TN, mu, color=SCOL[sv], ls=ELS[e], lw=1.8, marker="o", ms=3.5, label=f"{e} {sv} (n={len(d)})")
                ax.fill_between(TN, mu - se, mu + se, color=SCOL[sv], alpha=0.12, lw=0)
        ax.set_xticks(TN); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        if i == 0: ax.set_title(v, loc="left", fontsize=11)
        if j == 0: ax.set_ylabel(f"{lab}\nvalue")
        ax.legend(fontsize=6.5, loc="best")
    ax = axs[-1, j]
    for e, (m, F) in DATA.items():
        ids = m.index[m.group == v]
        for (f, lab), mk in zip(FEAT, ("o", "s", "^", "D")):
            r = []
            for t in T:
                x = F[t][f].reindex(ids); y = m.loc[ids, "rate"]
                ok = x.notna() & y.notna(); r.append(stats.spearmanr(x[ok], y[ok])[0] if ok.sum() > 9 else np.nan)
            ax.plot(TN, r, color=ECOL[e], ls=ELS[e], marker=mk, ms=5, lw=1.2, label=f"{f} {e}")
    ax.axhline(0, color=INK2, lw=0.7); ax.set_ylim(-0.8, 0.8); ax.set_xticks(TN); ax.set_xlabel("dpi")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    if j == 0: ax.set_ylabel("ρ (value on the day\nvs severity index)")
h = [plt.Line2D([], [], color=SCOL["high"], lw=2), plt.Line2D([], [], color=SCOL["low"], lw=2), plt.Line2D([], [], color=INK2, ls="-"),
     plt.Line2D([], [], color=INK2, ls="--")] + [plt.Line2D([], [], color=INK2, marker=mk, ls="") for mk in ("o", "s", "^", "D")]
fig.legend(h, ["high severity (> 8 %/day)", "low severity (< 2 %/day)", "Exp4", "Exp5"] + [f for f, _ in FEAT], loc="upper right", ncol=8,
           fontsize=8.5, bbox_to_anchor=(0.995, 0.985))
fig.suptitle("Values on each dpi: high- vs low-severity disks inside each genotype (" + ("same features as the change figure" if SET == "same" else "features whose level recurs best") + ", mean ± SE)",
             x=0.01, y=0.995, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.003, "Severity index = slope of BlackBird hyphae % over 1–10 dpi per disk. Bottom row: Spearman ρ of each feature's value on the day with the "
         "severity index over all disks of the genotype (green Exp4, violet Exp5; marker = feature).", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.01, 1, 0.965)); fig.savefig(out / f"fig_recurring_levels_{SET}.png", dpi=125); plt.close(fig)
print("ok")

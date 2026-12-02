"""Average spectral change of ALL disease disks vs ALL defense disks, Exp4 and Exp5, with the Exp4 pipeline's groups.

Groups (exp4_pipeline/common.py): class from Blackbird hyphae at 10 dpi (disease >= 50 %, defense < 25 %);
resistant vines = every accession except Chardonnay. Three groups: resistant defense, resistant disease, Chardonnay disease.
Spectra = the pixel route (raw cubes) of each experiment's exp4/exp5_pipeline/results/pixel. Unpaired: every disk counts.

  figG_class_change_spectra.png  mean change spectrum (0->1, 0->3, 0->6, 3->6 dpi) per group, mean +- SE over disks
  figH_disease_minus_defense.png resistant disease minus resistant defense, Exp4 vs Exp5 on the same axes
  figI_level_spectra.png         mean reflectance per group at 0 dpi and 6 dpi
  class_change_spectra.csv       the plotted means and SEs
Usage: exp45_class_spectra.py OUT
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
GROUPS = {"resistant, defense": ("#2a78d6", "--"), "resistant, disease": ("#eb6834", "-"), "Chardonnay, disease": ("#8a8984", ":")}
TIMES = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]
INTS = [("0 dpi", "1 dpi"), ("0 dpi", "3 dpi"), ("0 dpi", "6 dpi"), ("3 dpi", "6 dpi")]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def load(root):
    m = pd.read_csv(root / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    m["cls"] = np.where(m.hyphae_10dpi >= 50, "disease", np.where(m.hyphae_10dpi < 25, "defense", "mid"))
    m["grp"] = np.where(m.group == "Chardonnay", "Chardonnay, " + m.cls, "resistant, " + m.cls)
    d = pd.read_csv(root / "pixel/indices.csv", dtype={"cond": str})
    d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(root / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    BW = 5; nb = len(wl) // BW * BW; wlb = wl[:nb].reshape(-1, BW).mean(1)
    X = {t: pd.DataFrame(S[S.dpi == t].iloc[:, 4:].values.astype(float)[:, :nb].reshape(-1, nb // BW, BW).mean(2),
                         index=S[S.dpi == t].id.values) for t in TIMES}
    return m, X, wlb


D = {e: load(r) for e, r in EXP.items()}
rows = []


def stat(m, X, grp, t0, t1):
    ids = m.index[m.grp == grp]
    if t0 is None:
        A = X[t1].loc[X[t1].index.intersection(ids)]
    else:
        c = X[t1].index.intersection(X[t0].index).intersection(ids)
        A = X[t1].loc[c] - X[t0].loc[c]
    return A.mean().values, A.sem().values, len(A)


# ---------- G: change spectra per group
fig, axs = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True)
for r_, (e, (m, X, wl)) in enumerate(D.items()):
    for c_, (t0, t1) in enumerate(INTS):
        ax = axs[r_, c_]
        for g, (col, ls) in GROUPS.items():
            mu, se, n = stat(m, X, g, t0, t1)
            ax.plot(wl, mu, color=col, ls=ls, lw=1.8, label=f"{g} (n={n})"); ax.fill_between(wl, mu - se, mu + se, color=col, alpha=0.15, lw=0)
            rows += [dict(exp=e, group=g, interval=f"{t0}->{t1}", wl=w, mean=a, se=b, n=n) for w, a, b in zip(wl, mu, se)]
        ax.axhline(0, color=INK2, lw=0.7)
        for v in (550, 680, 720): ax.axvline(v, color=GRID, lw=1, zorder=0)
        ax.set_title(f"{e} · change {t0.split()[0]}→{t1}", loc="left")
        if c_ == 0: ax.set_ylabel("change in reflectance")
        if r_ == 1: ax.set_xlabel("wavelength (nm)")
NN = {e: {g: int((m.grp == g).sum()) for g in GROUPS} for e, (m, X, wl) in D.items()}
fig.legend([plt.Line2D([], [], color=c, ls=l, lw=2) for c, l in GROUPS.values()],
           [f"{g} (Exp4 n={NN['Exp4'][g]}, Exp5 n={NN['Exp5'][g]})" for g in GROUPS], loc="upper right", ncol=3, fontsize=8.5, bbox_to_anchor=(0.995, 0.955))
fig.suptitle("Average change spectrum of all disks per class (no leaf pairing)",
             x=0.01, ha="left", fontsize=10.5, fontweight="bold")
fig.text(0.01, 0.005, "Mean ± SE over disks. Class from BlackBird hyphae at 10 dpi: defended < 25 %, diseased ≥ 50 %. Grey lines at 550, 680, 720 nm.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.94)); fig.savefig(out / "figG_class_change_spectra.png", dpi=160); plt.close(fig)
pd.DataFrame(rows).to_csv(out / "class_change_spectra.csv", index=False)

# ---------- H: resistant disease minus defense, both experiments
fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
for ax, (t0, t1) in zip(axs, INTS):
    for e, (m, X, wl) in D.items():
        a, sa, na = stat(m, X, "resistant, disease", t0, t1); b, sb, nb_ = stat(m, X, "resistant, defense", t0, t1)
        mu, se = a - b, np.sqrt(sa ** 2 + sb ** 2)
        ax.plot(wl, mu, color=ECOL[e], lw=1.8, label=f"{e} ({na} vs {nb_} disks)"); ax.fill_between(wl, mu - 1.96 * se, mu + 1.96 * se, color=ECOL[e], alpha=0.15, lw=0)
    ax.axhline(0, color=INK2, lw=0.7)
    for v, nm, ha in ((550, "green", "center"), (680, "red ", "right"), (720, " red edge", "left")):
        ax.axvline(v, color=GRID, lw=1, zorder=0); ax.text(v, 1.01, nm, fontsize=7, color=INK2, ha=ha, va="bottom", transform=ax.get_xaxis_transform())
    ax.set_title(f"change {t0.split()[0]}→{t1}", loc="left", pad=14); ax.set_xlabel("wavelength (nm)"); ax.legend(fontsize=7.5, loc="lower left")
axs[0].set_ylabel("diseased − defended\nchange in reflectance")
fig.suptitle("All diseased minus all defended disks on resistant vines (95 % CI band): above 0 = the diseased disks rose more / fell less",
             x=0.01, ha="left", fontsize=10.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(out / "figH_disease_minus_defense.png", dpi=160); plt.close(fig)

# ---------- I: level spectra
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, t in zip(axs, ["0 dpi", "6 dpi"]):
    for e, (m, X, wl) in D.items():
        for g, (col, ls) in list(GROUPS.items())[:2]:
            mu, se, n = stat(m, X, g, None, t)
            ax.plot(wl, mu, color=ECOL[e], ls=ls, lw=1.6, label=f"{e} · {g.split(', ')[1]} (n={n})")
    ax.set_title(f"Mean reflectance at {t}, resistant vines", loc="left"); ax.set_xlabel("wavelength (nm)"); ax.legend(fontsize=7.5, loc="upper left")
axs[0].set_ylabel("reflectance")
fig.suptitle("Absolute spectra: dashed = defended, solid = diseased", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
fig.tight_layout(); fig.savefig(out / "figI_level_spectra.png", dpi=160); plt.close(fig)

# console: band summaries
B = {"blue 450-490": (450, 490), "green 545-555": (545, 555), "red 660-680": (660, 680), "NIR 760-880": (760, 880)}
for e, (m, X, wl) in D.items():
    print(f"== {e}: groups", m.grp.value_counts().to_dict())
    for t0, t1 in INTS:
        a, sa, _ = stat(m, X, "resistant, disease", t0, t1); b, sb, _ = stat(m, X, "resistant, defense", t0, t1)
        s = "  ".join(f"{k}: {np.mean((a - b)[(wl >= lo) & (wl <= hi)]):+.4f} (z={np.mean((a - b)[(wl >= lo) & (wl <= hi)]) / np.mean(np.sqrt(sa ** 2 + sb ** 2)[(wl >= lo) & (wl <= hi)]):+.1f})" for k, (lo, hi) in B.items())
        print(f"   {t0}->{t1}  disease-defense  {s}")

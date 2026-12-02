"""Exp5 spectral signatures for every accession x isolate x time, and the isolate differences.

Fig 1  signatures_reflectance.png   mean reflectance, rows = accession, columns = isolate, one line per time point
Fig 2  signatures_change.png        change from the same disk's 0 dpi spectrum (mean ± SE), same layout
Fig 3  isolate_differences.png      isolate minus the mean of all isolates on the SAME LEAF, of the change from 0 dpi;
                                    rows = accession, columns = time point, one line per isolate (mean ± SE over leaves)
Fig 4  index_change_heatmap.png     change from 0 dpi of each index, accession x isolate (rows) by time (columns), in SD units
Also signatures_mean.csv (long table: accession, isolate, time, n, wavelength, mean, se, change, change_se).
Usage: exp5_signatures.py SPECTRA_MEAN.csv INDICES.csv OUTDIR
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from design import TIMES

ISO = ["258", "281", "287", "288", "300", "301", "G19"]
LIN = {"258": "IL", "281": "IL", "287": "IL", "288": "B", "300": "B", "301": "?", "G19": "NY"}
ICOL = {"258": "#c0392b", "281": "#e67e22", "287": "#d4ac0d", "288": "#2a78d6", "300": "#4bb5c9", "301": "#7a7a7a", "G19": "#1baf7a"}
TCOL = dict(zip(TIMES, ["#222222", "#3b6fd1", "#22a884", "#e8a202", "#d1342f"]))
IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]

sp_csv, ix_csv, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(ix_csv, dtype={"cond": str})
d["leaf"] = d.group + "_" + d.rep.astype(float).astype(int).astype(str)
sp = pd.read_csv(sp_csv, dtype={"cond": str})
wl = sp.columns[5:].astype(float).values
S = d[["folder", "name", "id", "group", "cond", "leaf", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
M = S[["id", "group", "cond", "leaf", "dpi"]].reset_index(drop=True)
X = S.iloc[:, 7:].values.astype(float)
acc = sorted(M.group.unique())

# change from the same disk's 0 dpi
b = M[M.dpi == TIMES[0]]
base = pd.DataFrame(X[b.index], index=b.id.values)
has = M.id.isin(base.index).values
C = np.full_like(X, np.nan); C[has] = X[has] - base.loc[M.id[has]].values
# leaf-centred change: isolate minus mean of all isolates on that leaf at that time
Cc = C - pd.DataFrame(C).groupby([M.leaf.values, M.dpi.values]).transform("mean").values
nleaf = M.groupby(["leaf", "dpi"]).cond.transform("nunique").values
Cc[nleaf < 3] = np.nan  # needs at least 3 isolates on the leaf for a meaningful leaf mean


def ms(A, m):
    a_ = A[m]; a_ = a_[~np.isnan(a_).any(1)]
    if len(a_) == 0:
        return None, None, 0
    return a_.mean(0), (a_.std(0, ddof=1) / np.sqrt(len(a_)) if len(a_) > 1 else np.zeros(a_.shape[1])), len(a_)


def grid(A, fname, ylabel, band, zero, title):
    fig, axs = plt.subplots(len(acc), len(ISO), figsize=(2.55 * len(ISO), 2.05 * len(acc)), sharex=True, sharey=True)
    for i, g in enumerate(acc):
        for j, iso in enumerate(ISO):
            ax = axs[i, j]
            for tp in TIMES:
                mu, se, n = ms(A, ((M.group == g) & (M.cond == iso) & (M.dpi == tp)).values)
                if n == 0 or (zero and tp == TIMES[0]):
                    continue
                ax.plot(wl, mu, color=TCOL[tp], lw=1.0, label=tp)
                if band:
                    ax.fill_between(wl, mu - se, mu + se, color=TCOL[tp], alpha=0.18, lw=0)
            if zero:
                ax.axhline(0, color="k", lw=0.5)
            n6 = int(((M.group == g) & (M.cond == iso) & (M.dpi == TIMES[-1])).sum())
            ax.text(0.03, 0.93, f"n={n6}", transform=ax.transAxes, fontsize=6.5, va="top", color="#555")
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(f"isolate {iso} ({LIN[iso]})", fontsize=9, color=ICOL[iso])
            if j == 0:
                ax.set_ylabel(g, fontsize=9)
            if i == len(acc) - 1:
                ax.set_xlabel("wavelength (nm)", fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, ncol=len(l), loc="upper right", bbox_to_anchor=(0.995, 0.975))
    fig.suptitle(title, fontsize=11); fig.supylabel(ylabel, fontsize=9)
    fig.tight_layout(rect=(0.01, 0, 1, 0.985)); fig.savefig(out / fname, dpi=140); plt.close(fig)


grid(X, "signatures_reflectance.png", "reflectance", False, False,
     "Exp5 – mean reflectance of every accession × isolate, one line per time point (n = disks at 6 dpi)")
grid(C, "signatures_change.png", "change in reflectance from the same disk at 0 dpi (mean ± SE)", True, True,
     "Exp5 – spectral change from 0 dpi for every accession × isolate × time")

# Fig 3 isolate differences
fig, axs = plt.subplots(len(acc), len(TIMES) - 1, figsize=(3.5 * (len(TIMES) - 1), 2.25 * len(acc)), sharex=True, sharey=True)
for i, g in enumerate(acc):
    for j, tp in enumerate(TIMES[1:]):
        ax = axs[i, j]
        for iso in ISO:
            mu, se, n = ms(Cc, ((M.group == g) & (M.cond == iso) & (M.dpi == tp)).values)
            if n < 3:
                continue
            ax.plot(wl, mu, color=ICOL[iso], lw=1.1, label=f"{iso} ({LIN[iso]})")
            ax.fill_between(wl, mu - se, mu + se, color=ICOL[iso], alpha=0.15, lw=0)
        ax.axhline(0, color="k", lw=0.5); ax.tick_params(labelsize=7)
        for v in (550, 680, 720):
            ax.axvline(v, color="#bbb", lw=0.4, ls=":")
        if i == 0:
            ax.set_title(f"0 → {tp}", fontsize=10)
        if j == 0:
            ax.set_ylabel(g, fontsize=9)
        if i == len(acc) - 1:
            ax.set_xlabel("wavelength (nm)", fontsize=8)
axs[0, 0].legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left")
fig.suptitle("Exp5 – isolate differences: change from 0 dpi, each isolate minus the mean of all isolates on the same leaf (mean ± SE over leaves; dotted: 550, 680, 720 nm)", fontsize=10)
fig.supylabel("reflectance difference from the leaf mean", fontsize=9)
fig.tight_layout(rect=(0.01, 0, 1, 0.98)); fig.savefig(out / "isolate_differences.png", dpi=140); plt.close(fig)

# Fig 4 index heatmap (change from 0 dpi, scaled by each index's between-disk SD of the change at the last time)
b0 = d[d.dpi == TIMES[0]].set_index("id")[IDX]
ch = d[d.id.isin(b0.index)].copy(); ch[IDX] = ch[IDX].values - b0.loc[ch.id, IDX].values
sd = ch[ch.dpi == TIMES[-1]][IDX].std()
mean = ch[ch.dpi != TIMES[0]].groupby(["group", "cond", "dpi"])[IDX].mean()
mean.to_csv(out / "index_change_means.csv")
fig, axs = plt.subplots(1, len(IDX), figsize=(1.75 * len(IDX), 8.2), sharey=True)
rows = [(g, i) for g in acc for i in ISO]
for ax, ix in zip(axs, IDX):
    Z = np.array([[mean[ix].get((g, i, tp), np.nan) / sd[ix] for tp in TIMES[1:]] for g, i in rows])
    im = ax.imshow(Z, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_title(ix, fontsize=9); ax.set_xticks(range(len(TIMES) - 1)); ax.set_xticklabels([t.split()[0] for t in TIMES[1:]], fontsize=7)
    for k in range(1, len(acc)):
        ax.axhline(k * len(ISO) - 0.5, color="k", lw=0.8)
    ax.set_xlabel("dpi", fontsize=8)
axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels([f"{g[:10]}  {i}" for g, i in rows], fontsize=7)
fig.colorbar(im, ax=axs, fraction=0.012, pad=0.01, label="mean change from 0 dpi (in SD of the 6 dpi change between disks)")
fig.suptitle("Exp5 – index change from 0 dpi, every accession × isolate × time", fontsize=11, x=0.45)
fig.savefig(out / "index_change_heatmap.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# long table
recs = []
for g in acc:
    for iso in ISO:
        for tp in TIMES:
            m = ((M.group == g) & (M.cond == iso) & (M.dpi == tp)).values
            mu, se, n = ms(X, m); cm, cs, _ = ms(C, m)
            if n:
                recs.append(pd.DataFrame(dict(accession=g, isolate=iso, time=tp, n=n, wavelength=wl, mean=mu, se=se,
                                              change=cm if cm is not None else np.nan, change_se=cs if cs is not None else np.nan)))
pd.concat(recs).round(5).to_csv(out / "signatures_mean.csv", index=False)
print("written:", sorted(p.name for p in out.iterdir()))

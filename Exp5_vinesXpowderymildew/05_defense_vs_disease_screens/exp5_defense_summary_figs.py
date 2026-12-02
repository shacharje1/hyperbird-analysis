"""Exp5: summary figures for the same-leaf defense vs disease comparison (two splits: hyphae and spores at 10 dpi).

Same definitions as exp5_defense_vs_disease.py: per BlackBird measure, disk = disease if >= 50 %, defense if < 25 %;
leaves carrying both classes; per leaf, mean of disease disks minus mean of defense disks. Tests = one-sample t over
leaves, BH-FDR over all change tests of a split (as in the main script).

  fig1_design.png        which leaves/disks enter the comparison, and how far apart the two classes are in BlackBird
  fig2_trajectories.png  change from 0 dpi, disease minus defense, per index, both splits (mean +- SE over leaves)
  fig3_test_map.png      t statistic for every index x interval, both splits; dots p<0.05, none survive FDR
  fig4_spectra.png       disease minus defense change spectra from 0 dpi, at 1/2/3/6 dpi, both splits
  fig5_per_leaf.png      the per-leaf values behind the strongest index (CIgreen, change 0->3 dpi), by accession
  fig6_each_class.png    defended and diseased disks separately: which class drives the difference
Usage: exp5_defense_summary_figs.py OUTDIR_OF_FULL_RUN   (reads indices.csv, spectra_mean.csv, blackbird/disk_measures.csv)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from statsmodels.stats.multitest import multipletests

base = Path(sys.argv[1]); out = base / "defense_vs_disease_summary"; out.mkdir(exist_ok=True)
TIMES = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; TN = {t: float(t.split()[0]) for t in TIMES}
IDX = ["CIgreen", "NDVI", "a*", "ARI", "PRI", "PSRI", "L*", "b*", "CRI1", "CRI2"]
SPLITS = {"hyphae_10dpi": ("Hyphae split", "#2a78d6"), "spores_10dpi": ("Spore split", "#eb6834")}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})

m = pd.read_csv(base / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
d = pd.read_csv(base / "indices.csv", dtype={"cond": str})
sp = pd.read_csv(base / "spectra_mean.csv"); wl = sp.columns[5:].astype(float).values
S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
BW = 5; nb = len(wl) // BW * BW; wlb = wl[:nb].reshape(-1, BW).mean(1)
SPX = {t: pd.DataFrame(S[S.dpi == t].iloc[:, 4:].values.astype(float)[:, :nb].reshape(-1, nb // BW, BW).mean(2),
                       index=S[S.dpi == t].id.values) for t in TIMES}
IX = {t: d[d.dpi == t].set_index("id")[IDX] for t in TIMES}


def classes(by):
    c = m.assign(cls=np.where(m[by] >= 50, "disease", np.where(m[by] < 25, "defense", "mid")))
    c = c[c.cls != "mid"]; nleaf = c.groupby("leaf").cls.nunique()
    return c[c.leaf.isin(nleaf.index[nleaf == 2])]


def leafdiff(val, k):
    v = val.loc[val.index.intersection(k.index)].dropna(how="all")
    g = v.groupby([k.leaf.reindex(v.index), k.cls.reindex(v.index)]).mean()
    dis, dfn = g.xs("disease", level=1), g.xs("defense", level=1)
    c = dis.index.intersection(dfn.index)
    return dis.loc[c] - dfn.loc[c]


def chg(D, t0, t1, per_day=False):
    ids = D[t1].index.intersection(D[t0].index)
    return (D[t1].loc[ids] - D[t0].loc[ids]) / ((TN[t1] - TN[t0]) if per_day else 1)


K = {by: classes(by) for by in SPLITS}
INTA = [("0 dpi", t) for t in TIMES[1:]]
INTB = [(TIMES[i], TIMES[i + 1]) for i in range(len(TIMES) - 1)]
rows = []
for by, k in K.items():
    for t0, t1 in INTA + INTB:
        pdy = (t0, t1) in INTB and t0 != "0 dpi"
        L = leafdiff(chg(IX, t0, t1, pdy), k)
        for ix in IDX:
            x = L[ix].dropna(); t_, p_ = stats.ttest_1samp(x, 0)
            rows.append(dict(split=by, kind="from 0 dpi" if (t0, t1) in INTA else "day-to-day", t0=t0, t1=t1, index=ix,
                             n=len(x), mean=x.mean(), se=x.sem(), t=t_, p=p_, frac_pos=(x > 0).mean()))
R = pd.DataFrame(rows).drop_duplicates(["split", "t0", "t1", "index"])  # 0->1 dpi is in both sets
for by in SPLITS:
    s = (R.split == by) & R.p.notna(); R.loc[s, "q"] = multipletests(R.p[s], method="fdr_bh")[1]
R.to_csv(out / "summary_tests.csv", index=False)

# ---------- fig 1: design
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (by, (lab, col)) in zip(axs, SPLITS.items()):
    k = K[by]; acc = sorted(k.group.unique())
    for i, a in enumerate(acc):
        for j, (cls, mk) in enumerate((("defense", "o"), ("disease", "o"))):
            v = k[(k.group == a) & (k.cls == cls)]
            x = i + (j - 0.5) * 0.36 + np.random.default_rng(i * 2 + j).uniform(-0.07, 0.07, len(v))
            ax.scatter(x, v[by], s=22, marker=mk, facecolor=col if cls == "disease" else SURF, edgecolor=col, lw=1.2,
                       zorder=3, label=cls if i == 0 else None)
        nl = k[k.group == a].leaf.nunique()
        ax.text(i, 104, f"{nl} leaf" if nl == 1 else f"{nl} leaves", ha="center", fontsize=8, color=INK2)
    ax.axhspan(25, 50, color=GRID, zorder=0); ax.text(-0.45, 37.5, "excluded (25–50 %)", ha="left", va="center", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(acc))); ax.set_xticklabels(acc, fontsize=8); ax.set_ylim(-3, 110)
    ax.set_ylabel(f"BlackBird {by.split('_')[0]} at 10 dpi (%)")
    ax.set_title(f"{lab}: {k.leaf.nunique()} leaves, {len(k)} disks", loc="left", pad=18)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=8, borderaxespad=0.2)
fig.suptitle("Which disks are compared: each leaf carries both a defended (< 25 %) and a diseased (≥ 50 %) disk",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig(out / "fig1_design.png", dpi=160); plt.close(fig)

# ---------- fig 2: trajectories (change from 0 dpi), 6 key indices
KEY = ["CIgreen", "NDVI", "a*", "ARI", "PRI", "L*"]
fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.4)); axs = axs.ravel()
for ax, ix in zip(axs, KEY):
    for o, (by, (lab, col)) in enumerate(SPLITS.items()):
        r = R[(R.split == by) & (R.kind == "from 0 dpi") & (R["index"] == ix)].set_index("t1").reindex(TIMES[1:])
        x = np.array([0] + [TN[t] for t in TIMES[1:]]) + (o - 0.5) * 0.12
        y = np.r_[0, r["mean"].values]; e = np.r_[0, r.se.values]; p = np.r_[1, r.p.values]
        ax.plot(x, y, color=col, lw=2, label=lab, zorder=2)
        ax.errorbar(x[1:], y[1:], yerr=e[1:], fmt="none", ecolor=col, elinewidth=1.2, capsize=0, zorder=2)
        ax.scatter(x[1:], y[1:], s=46, facecolor=np.where(p[1:] < 0.05, col, SURF), edgecolor=col, lw=1.6, zorder=3)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xticks([0, 1, 2, 3, 6]); ax.set_title(ix, loc="left"); ax.set_xlabel("dpi" if ix in KEY[3:] else "")
axs[0].set_ylabel("disease − defense\nchange from 0 dpi"); axs[3].set_ylabel("disease − defense\nchange from 0 dpi")
h, l = axs[0].get_legend_handles_labels()
h += [plt.Line2D([], [], marker="o", ls="", mfc=INK2, mec=INK2), plt.Line2D([], [], marker="o", ls="", mfc=SURF, mec=INK2)]
l += ["p < 0.05 (uncorrected)", "p ≥ 0.05"]
fig.legend(h, l, loc="upper right", ncol=4, fontsize=8.5, bbox_to_anchor=(0.995, 0.955))
_n = R[R.kind == "from 0 dpi"].n; NLEAF = str(int(_n.min())) if _n.min() == _n.max() else f"{int(_n.min())}–{int(_n.max())}"; BESTQ = R.q.min()
fig.suptitle("From 1–2 dpi, diseased disks stay greener than defended disks of the same leaf (higher CIgreen / NDVI, lower a*)",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.text(0.01, 0.005, f"Mean ± SE over leaves (n = {NLEAF}). No test survives BH-FDR (best q = {BESTQ:.2f}). Both classes lose green; the defended disks lose more (fig 6).",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.93)); fig.savefig(out / "fig2_trajectories.png", dpi=160); plt.close(fig)

# ---------- fig 3: t-statistic map
cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
cols = [("from 0 dpi", t0, t1) for t0, t1 in INTA] + [("day-to-day", t0, t1) for t0, t1 in INTB[1:]]
clab = [f"0→{t1.split()[0]}" for _, _, t1 in cols[:4]] + [f"{t0.split()[0]}→{t1.split()[0]}" for _, t0, t1 in cols[4:]]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
for ax, (by, (lab, col)) in zip(axs, SPLITS.items()):
    T = np.full((len(IDX), len(cols)), np.nan); P = T.copy()
    for j, (kind, t0, t1) in enumerate(cols):
        r = R[(R.split == by) & (R.t0 == t0) & (R.t1 == t1)].set_index("index").reindex(IDX)
        T[:, j], P[:, j] = r.t.values, r.p.values
    im = ax.imshow(T, cmap=cmap, vmin=-4, vmax=4, aspect="auto")
    for i in range(len(IDX)):
        for j in range(len(cols)):
            if P[i, j] < 0.05:
                ax.plot(j, i, "o", ms=5, mfc=INK, mec=SURF, mew=1)
    ax.axvline(3.5, color=SURF, lw=4)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(clab, fontsize=8); ax.set_yticks(range(len(IDX))); ax.set_yticklabels(IDX)
    ax.set_title(lab, loc="left", pad=20); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.text(1.5, -0.9, "change from 0 dpi", ha="center", fontsize=8, color=INK2); ax.text(5, -0.9, "day-to-day (dpi→dpi)", ha="center", fontsize=8, color=INK2)
cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02); cb.set_label("t  (orange: higher in diseased disks)"); cb.outline.set_visible(False)
fig.suptitle("Every index × interval, same-leaf t statistic. Dots: p < 0.05 uncorrected; none survive FDR",
             x=0.01, y=1.04, ha="left", fontsize=11, fontweight="bold")
fig.savefig(out / "fig3_test_map.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# ---------- fig 4: difference spectra
TC = {"hyphae_10dpi": ["#9ec5ef", "#5e9be0", "#2a78d6", "#103f80"], "spores_10dpi": ["#f6b89c", "#f08c5e", "#eb6834", "#9a3a12"]}
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
for ax, (by, (lab, col)) in zip(axs, SPLITS.items()):
    tc = dict(zip(TIMES[1:], TC[by]))
    for t1 in TIMES[1:]:
        L = leafdiff(chg(SPX, "0 dpi", t1), K[by]); mu, se = L.mean().values, L.sem().values
        ax.plot(wlb, mu, color=tc[t1], lw=1.8, label=f"0→{t1} (n={len(L)})")
        ax.fill_between(wlb, mu - se, mu + se, color=tc[t1], alpha=0.15, lw=0)
    ax.axhline(0, color=INK2, lw=0.7)
    for v, nm, ha in ((550, "green peak", "center"), (680, "red well ", "right"), (720, " red edge", "left")):
        ax.axvline(v, color=GRID, lw=1, zorder=0); ax.text(v, 1.01, nm, fontsize=7, color=INK2, ha=ha, va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xlabel("wavelength (nm)"); ax.set_title(lab, loc="left", pad=16); ax.legend(fontsize=8, loc="upper left")
axs[0].set_ylabel("disease − defense\nchange in reflectance from 0 dpi")
fig.suptitle("Where in the spectrum: same-leaf difference spectra (mean ± SE over leaves)", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig(out / "fig4_spectra.png", dpi=160); plt.close(fig)

# ---------- fig 5: per-leaf values, CIgreen 0->3 dpi
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (by, (lab, col)) in zip(axs, SPLITS.items()):
    L = leafdiff(chg(IX, "0 dpi", "3 dpi"), K[by])["CIgreen"].dropna()
    acc = L.index.str.rsplit("_", n=1).str[0]; A = sorted(set(acc))
    for i, a in enumerate(A):
        v = L[acc == a].values; x = i + np.random.default_rng(i).uniform(-0.12, 0.12, len(v))
        ax.scatter(x, v, s=34, facecolor=col, edgecolor=SURF, lw=1, zorder=3)
    r = R[(R.split == by) & (R.t0 == "0 dpi") & (R.t1 == "3 dpi") & (R["index"] == "CIgreen")].iloc[0]
    ax.axhline(0, color=INK2, lw=0.7); ax.axhline(L.mean(), color=col, lw=1.5, ls="--")
    ax.text(-0.45, L.mean(), f"mean {L.mean():+.3f}", color=INK, fontsize=8, va="bottom", ha="left")
    ax.set_xticks(range(len(A))); ax.set_xticklabels(A, fontsize=8); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(f"{lab}: {int((L > 0).sum())} of {len(L)} leaves above 0 (p = {r.p:.3f}, q = {r.q:.2f})", loc="left")
axs[0].set_ylabel("CIgreen change 0→3 dpi\ndisease − defense (per leaf)")
fig.suptitle("The strongest signal, leaf by leaf: CIgreen falls less in the diseased disk of a leaf than in its defended disk",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig(out / "fig5_per_leaf.png", dpi=160); plt.close(fig)

# ---------- fig 6: each class on its own (change from 0 dpi, mean over leaves of the class mean)
fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.4), sharex=True)
for r_, (by, (lab, col)) in enumerate(SPLITS.items()):
    k = K[by]
    for c_, ix in enumerate(["CIgreen", "NDVI", "a*"]):
        ax = axs[r_, c_]
        for cls, ls, fc in (("defense", "--", SURF), ("disease", "-", col)):
            ids = k.index[k.cls == cls]; mu, se = [0.0], [0.0]
            for t in TIMES[1:]:
                ch = chg(IX, "0 dpi", t)[ix]; v = ch.loc[ch.index.intersection(ids)]
                g = v.groupby(k.leaf.reindex(v.index)).mean(); mu.append(g.mean()); se.append(g.sem())
            x = [TN[t] for t in TIMES]; mu, se = np.array(mu), np.array(se)
            ax.plot(x, mu, color=col, lw=2, ls=ls, label=f"{cls} disks", zorder=2)
            ax.errorbar(x[1:], mu[1:], yerr=se[1:], fmt="none", ecolor=col, elinewidth=1.2, zorder=2)
            ax.scatter(x[1:], mu[1:], s=40, facecolor=fc, edgecolor=col, lw=1.6, zorder=3)
        ax.axhline(0, color=INK2, lw=0.7, zorder=1); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xticks([0, 1, 2, 3, 6]); ax.set_title(f"{lab} · {ix}", loc="left")
        if r_ == 1: ax.set_xlabel("dpi")
        if c_ == 0: ax.set_ylabel("change from 0 dpi"); ax.legend(fontsize=8, loc="best")
fig.suptitle("Both classes lose green after inoculation; the DEFENDED disks lose more (defense-linked chlorosis, or green-island effect of mildew)",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.text(0.01, 0.005, "Mean ± SE over leaves of each leaf's class mean; same leaves as figs 2–5. Solid/filled: diseased; dashed/open: defended. The 2 dpi bump in all disks is a scan-day effect; it cancels in the same-leaf difference.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(out / "fig6_each_class.png", dpi=160); plt.close(fig)
print(R.sort_values("p").head(10)[["split", "t0", "t1", "index", "n", "mean", "p", "q", "frac_pos"]].round(4).to_string(index=False))

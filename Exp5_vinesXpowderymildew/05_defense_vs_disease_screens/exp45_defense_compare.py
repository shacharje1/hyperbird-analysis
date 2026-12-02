"""Exp4 vs Exp5: defense vs disease with identical criteria in both experiments.

Classification (per BlackBird measure at 10 dpi, as in exp4/exp5_defense_vs_disease.py): disease >= 50 %, defense < 25 %,
25-50 % excluded. Two splits: hyphae_10dpi and spores_10dpi.
  same-leaf  leaves carrying both classes; per leaf, mean of disease disks minus mean of defense disks; t-test over leaves
  all disks  every classified disk (no pairing); class means +- SE over disks; Welch t-test disease vs defense
Outputs (OUT):
  tests_same_leaf.csv, tests_all_disks.csv      every index x time x split x experiment
  figA_levels.png       same-leaf difference in LEVEL at each scan (0 dpi shows the starting offset)
  figB_each_class.png   change from 0 dpi, defense and disease separately, same leaves, Exp4 vs Exp5
  figC_all_disks.png    as B but every classified disk (no pairing)
  figD_replication.png  t of every same-leaf test, Exp4 vs Exp5 (does the pattern repeat?)
  figE_spectra.png      same-leaf difference spectra of the change 0->3 and 0->6 dpi, Exp4 vs Exp5
  figF_counts.png       how many disks fall in each class, per accession x isolate, both experiments
Usage: exp45_defense_compare.py OUT
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

SA = Path("/path/to/analysis")
EXP = {"Exp4": dict(ix=SA / "Exp4_analysis/batch_v1/indices.csv", sp=SA / "Exp4_analysis/batch_v1/spectra_mean.csv",
                    bb=SA / "Exp4_analysis/blackbird/out/disk_measures.csv", col="#1baf7a"),
       "Exp5": dict(ix=SA / ("Exp5_analysis/" + os.environ.get("EXP5_FULL", "full_2026-11-26") + "/indices.csv"), sp=SA / ("Exp5_analysis/" + os.environ.get("EXP5_FULL", "full_2026-11-26") + "/spectra_mean.csv"),
                    bb=SA / ("Exp5_analysis/" + os.environ.get("EXP5_FULL", "full_2026-11-26") + "/blackbird/disk_measures.csv"), col="#6250d6")}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
TIMES = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; TN = {t: float(t.split()[0]) for t in TIMES}
IDX = ["CIgreen", "NDVI", "a*", "ARI", "PRI", "PSRI", "L*", "b*", "CRI1", "CRI2"]
SPLITS = {"hyphae_10dpi": "Hyphae split", "spores_10dpi": "Spore split"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})


def load(e):
    c = EXP[e]
    m = pd.read_csv(c["bb"], dtype={"cond": str}).set_index("id")
    d = pd.read_csv(c["ix"], dtype={"cond": str})
    d = d[d.dpi.isin(TIMES)]
    sp = pd.read_csv(c["sp"]); wl = sp.columns[5:].astype(float).values
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    BW = 5; nb = len(wl) // BW * BW; wlb = wl[:nb].reshape(-1, BW).mean(1)
    SPX = {t: pd.DataFrame(S[S.dpi == t].iloc[:, 4:].values.astype(float)[:, :nb].reshape(-1, nb // BW, BW).mean(2),
                           index=S[S.dpi == t].id.values) for t in TIMES}
    IX = {t: d[d.dpi == t].groupby("id")[IDX].mean() for t in TIMES}
    return m, IX, SPX, wlb


def classify(m, by, paired):
    c = m.assign(cls=np.where(m[by] >= 50, "disease", np.where(m[by] < 25, "defense", "mid")))
    c = c[c.cls != "mid"]
    if paired:
        n = c.groupby("leaf").cls.nunique(); c = c[c.leaf.isin(n.index[n == 2])]
    return c


def leafdiff(val, k):
    v = val.loc[val.index.intersection(k.index)].dropna(how="all")
    g = v.groupby([k.leaf.reindex(v.index), k.cls.reindex(v.index)]).mean()
    dis, dfn = g.xs("disease", level=1), g.xs("defense", level=1)
    c = dis.index.intersection(dfn.index)
    return dis.loc[c] - dfn.loc[c]


def chg(D, t0, t1):
    ids = D[t1].index.intersection(D[t0].index)
    return D[t1].loc[ids] - D[t0].loc[ids]


DATA = {e: load(e) for e in EXP}
rows, rows_all = [], []
for e, (m, IX, SPX, wlb) in DATA.items():
    for by in SPLITS:
        kp, ka = classify(m, by, True), classify(m, by, False)
        for t in TIMES:
            for kind, val in (("level", IX[t]), ("change from 0 dpi", chg(IX, "0 dpi", t) if t != "0 dpi" else None)):
                if val is None:
                    continue
                L = leafdiff(val, kp)
                for ix in IDX:
                    x = L[ix].dropna(); tt, p = stats.ttest_1samp(x, 0)
                    rows.append(dict(exp=e, split=by, kind=kind, dpi=t, index=ix, n_leaves=len(x), diff=x.mean(), se=x.sem(), t=tt, p=p,
                                     frac_pos=(x > 0).mean()))
                v = val.loc[val.index.intersection(ka.index)]
                for ix in IDX:
                    a = v.loc[ka.cls.reindex(v.index) == "disease", ix].dropna(); b = v.loc[ka.cls.reindex(v.index) == "defense", ix].dropna()
                    tt, p = stats.ttest_ind(a, b, equal_var=False)
                    rows_all.append(dict(exp=e, split=by, kind=kind, dpi=t, index=ix, n_disease=len(a), n_defense=len(b),
                                         mean_disease=a.mean(), se_disease=a.sem(), mean_defense=b.mean(), se_defense=b.sem(),
                                         diff=a.mean() - b.mean(), t=tt, p=p))
R, RA = pd.DataFrame(rows), pd.DataFrame(rows_all)
for T in (R, RA):
    T["q"] = np.nan
    for (e, by), g in T[T.kind == "change from 0 dpi"].groupby(["exp", "split"]):
        ok = g.p.notna(); T.loc[g.index[ok], "q"] = multipletests(g.p[ok], method="fdr_bh")[1]
R.to_csv(out / "tests_same_leaf.csv", index=False); RA.to_csv(out / "tests_all_disks.csv", index=False)
KEY = ["CIgreen", "NDVI", "a*", "ARI", "PRI", "L*"]


def legend_exp(fig, extra=()):
    h = [plt.Line2D([], [], color=EXP[e]["col"], lw=2) for e in EXP] + [x[0] for x in extra]
    fig.legend(h, list(EXP) + [x[1] for x in extra], loc="upper right", ncol=len(h), fontsize=8.5, bbox_to_anchor=(0.995, 0.955))


# ---------- A: level difference at each scan
fig, axs = plt.subplots(2, len(KEY), figsize=(15, 6.2), sharex=True)
for r_, by in enumerate(SPLITS):
    for c_, ix in enumerate(KEY):
        ax = axs[r_, c_]
        for o, e in enumerate(EXP):
            g = R[(R.exp == e) & (R.split == by) & (R.kind == "level") & (R["index"] == ix)].set_index("dpi").reindex(TIMES)
            x = np.array([TN[t] for t in TIMES]) + (o - 0.5) * 0.15; col = EXP[e]["col"]
            ax.plot(x, g["diff"], color=col, lw=2); ax.errorbar(x, g["diff"], yerr=g.se, fmt="none", ecolor=col, elinewidth=1.1)
            ax.scatter(x, g["diff"], s=34, facecolor=np.where(g.p < 0.05, col, SURF), edgecolor=col, lw=1.5, zorder=3)
        ax.axhline(0, color=INK2, lw=0.7); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xticks([0, 1, 2, 3, 6])
        ax.set_title(f"{ix}", loc="left")
        if c_ == 0: ax.set_ylabel(f"{SPLITS[by]}\ndisease − defense (level)")
        if r_ == 1: ax.set_xlabel("dpi")
legend_exp(fig, [(plt.Line2D([], [], marker="o", ls="", mfc=INK2, mec=INK2), "p < 0.05"), (plt.Line2D([], [], marker="o", ls="", mfc=SURF, mec=INK2), "p ≥ 0.05")])
fig.suptitle("Same leaf, diseased minus defended disk, at every scan (level, not change): in Exp4 the diseased disks start less green at 0 dpi",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out / "figA_levels.png", dpi=160); plt.close(fig)


# ---------- B / C: each class separately
def class_fig(paired, fname, title, note):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    for r_, by in enumerate(SPLITS):
        for c_, ix in enumerate(["CIgreen", "NDVI", "a*"]):
            ax = axs[r_, c_]
            for e, (m, IX, SPX, wlb) in DATA.items():
                k = classify(m, by, paired); col = EXP[e]["col"]
                for cls, ls, fc in (("defense", "--", SURF), ("disease", "-", col)):
                    ids = k.index[k.cls == cls]; mu, se = [0.0], [0.0]
                    for t in TIMES[1:]:
                        ch = chg(IX, "0 dpi", t)[ix]; v = ch.loc[ch.index.intersection(ids)].dropna()
                        if paired:
                            v = v.groupby(k.leaf.reindex(v.index)).mean()
                        mu.append(v.mean()); se.append(v.sem())
                    x = [TN[t] for t in TIMES]; mu, se = np.array(mu), np.array(se)
                    ax.plot(x, mu, color=col, lw=2, ls=ls, zorder=2); ax.errorbar(x[1:], mu[1:], yerr=se[1:], fmt="none", ecolor=col, elinewidth=1.1)
                    ax.scatter(x[1:], mu[1:], s=34, facecolor=fc, edgecolor=col, lw=1.5, zorder=3)
            ax.axhline(0, color=INK2, lw=0.7); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xticks([0, 1, 2, 3, 6])
            ax.set_title(f"{SPLITS[by]} · {ix}", loc="left")
            if c_ == 0: ax.set_ylabel("change from 0 dpi")
            if r_ == 1: ax.set_xlabel("dpi")
    legend_exp(fig, [(plt.Line2D([], [], color=INK2, lw=2), "diseased disks"), (plt.Line2D([], [], color=INK2, lw=2, ls="--"), "defended disks")])
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, 0.005, note, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93)); fig.savefig(out / fname, dpi=160); plt.close(fig)


class_fig(True, "figB_each_class.png", "Same leaves: change from 0 dpi in defended and diseased disks separately, Exp4 vs Exp5",
          "Mean ± SE over leaves of each leaf's class mean. Leaves carrying both classes only.")
class_fig(False, "figC_all_disks.png", "All classified disks (no leaf pairing): change from 0 dpi in defended and diseased disks, Exp4 vs Exp5",
          "Mean ± SE over disks. Defense < 25 %, disease ≥ 50 % of the BlackBird measure at 10 dpi; 25–50 % excluded.")

# ---------- D: replication of the same-leaf t statistics
fig, axs = plt.subplots(1, 2, figsize=(11, 5))
for ax, by in zip(axs, SPLITS):
    g = R[(R.split == by) & (R.kind == "change from 0 dpi")].pivot_table(index=["dpi", "index"], columns="exp", values="t").dropna()
    shade = {"1 dpi": "#c9c8c2", "2 dpi": "#9a9993", "3 dpi": "#6b6a65", "6 dpi": "#0b0b0b"}
    for t, gg in g.groupby(level=0):
        ax.scatter(gg.Exp4, gg.Exp5, s=36, color=shade[t], edgecolor=SURF, lw=0.8, label=f"0→{t}", zorder=3)
    for (t, ix), r in g.iterrows():
        if abs(r.Exp4) > 2 or abs(r.Exp5) > 2:
            ax.annotate(f"{ix} {t.split()[0]}", (r.Exp4, r.Exp5), fontsize=7, color=INK2, xytext=(3, 3), textcoords="offset points")
    lim = max(4, np.nanmax(np.abs(g.values)) + 0.5)
    ax.plot([-lim, lim], [-lim, lim], color=GRID, lw=1, zorder=1); ax.axhline(0, color=INK2, lw=0.6); ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    rho, p = stats.spearmanr(g.Exp4, g.Exp5); same = (np.sign(g.Exp4) == np.sign(g.Exp5)).mean()
    ax.set_title(f"{SPLITS[by]}: Spearman {rho:+.2f} (p = {p:.2g}); same sign {100 * same:.0f} %", loc="left")
    ax.set_xlabel("Exp4: t (disease − defense, same leaf)"); ax.set_ylabel("Exp5: t")
    ax.legend(fontsize=8, loc="upper left")
fig.suptitle("Does the defense vs disease pattern repeat? Every index × interval (change from 0 dpi), Exp4 against Exp5",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig(out / "figD_replication.png", dpi=160); plt.close(fig)

# ---------- E: difference spectra
fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
for r_, by in enumerate(SPLITS):
    for c_, t in enumerate(["3 dpi", "6 dpi"]):
        ax = axs[r_, c_]
        for e, (m, IX, SPX, wlb) in DATA.items():
            L = leafdiff(chg(SPX, "0 dpi", t), classify(m, by, True)); mu, se = L.mean().values, L.sem().values; col = EXP[e]["col"]
            ax.plot(wlb, mu, color=col, lw=1.8, label=f"{e} (n={len(L)} leaves)"); ax.fill_between(wlb, mu - se, mu + se, color=col, alpha=0.15, lw=0)
        ax.axhline(0, color=INK2, lw=0.7)
        for v, nm, ha in ((550, "green peak", "center"), (680, "red well ", "right"), (720, " red edge", "left")):
            ax.axvline(v, color=GRID, lw=1, zorder=0); ax.text(v, 1.01, nm, fontsize=7, color=INK2, ha=ha, va="bottom", transform=ax.get_xaxis_transform())
        ax.set_title(f"{SPLITS[by]} · change 0→{t}", loc="left", pad=14); ax.legend(fontsize=8, loc="upper left")
        if c_ == 0: ax.set_ylabel("disease − defense\nchange in reflectance")
        if r_ == 1: ax.set_xlabel("wavelength (nm)")
fig.suptitle("Same-leaf difference spectra, Exp4 vs Exp5 (mean ± SE over leaves)", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig(out / "figE_spectra.png", dpi=160); plt.close(fig)

# ---------- F: class counts per accession x isolate
fig, axs = plt.subplots(2, 2, figsize=(12, 7))
for r_, by in enumerate(SPLITS):
    for c_, e in enumerate(EXP):
        ax = axs[r_, c_]; m = DATA[e][0]
        c = m.assign(cls=np.where(m[by] >= 50, "disease", np.where(m[by] < 25, "defense", "mid")))
        frac = c.groupby(["group", "cond"]).cls.apply(lambda s: (s == "defense").mean() - (s == "disease").mean()).unstack()
        nd = c.groupby(["group", "cond"]).cls.apply(lambda s: f"{(s == 'defense').sum()}/{(s == 'disease').sum()}").unstack()
        im = ax.imshow(frac.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#eb6834", "#f0efec", "#2a78d6"]), vmin=-1, vmax=1, aspect="auto")
        for i in range(frac.shape[0]):
            for j in range(frac.shape[1]):
                ax.text(j, i, nd.values[i, j], ha="center", va="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(frac.shape[1])); ax.set_xticklabels(frac.columns); ax.set_yticks(range(frac.shape[0]))
        ax.set_yticklabels(frac.index if c_ == 0 else [], fontsize=8)
        ax.set_title(f"{e} · {SPLITS[by]}", loc="left"); ax.tick_params(length=0)
        for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=axs, shrink=0.6); cb.set_label("share defended − share diseased"); cb.outline.set_visible(False)
fig.suptitle("Disks per class (defended / diseased) for each accession × isolate; blue = mostly defended, orange = mostly diseased",
             x=0.01, y=0.99, ha="left", fontsize=11, fontweight="bold")
fig.savefig(out / "figF_counts.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# ---------- console summary
for by in SPLITS:
    print(f"\n=== {by}")
    for e, (m, *_ ) in DATA.items():
        kp = classify(m, by, True); ka = classify(m, by, False)
        print(f"  {e}: same-leaf {kp.leaf.nunique()} leaves / {len(kp)} disks; all classified {len(ka)} disks "
              f"(defense {int((ka.cls == 'defense').sum())}, disease {int((ka.cls == 'disease').sum())})")
    g = R[(R.split == by) & (R.kind == "change from 0 dpi")]
    print("  same-leaf q<0.05:", {e: int((g[g.exp == e].q < 0.05).sum()) for e in EXP}, " p<0.05:", {e: int((g[g.exp == e].p < 0.05).sum()) for e in EXP})
    g0 = R[(R.split == by) & (R.kind == "level") & (R.dpi == "0 dpi") & (R["index"].isin(["CIgreen", "NDVI", "a*"]))]
    print("  0 dpi level offset:\n", g0[["exp", "index", "diff", "p"]].round(4).to_string(index=False))
    ga = RA[(RA.split == by) & (RA.kind == "change from 0 dpi")]
    print("  all-disks q<0.05:", {e: int((ga[ga.exp == e].q < 0.05).sum()) for e in EXP})
    w = g.pivot_table(index=["dpi", "index"], columns="exp", values="t")
    print(f"  replication t: spearman {stats.spearmanr(w.Exp4, w.Exp5, nan_policy='omit')[0]:+.2f}, same sign {(np.sign(w.Exp4) == np.sign(w.Exp5)).mean():.2f}")

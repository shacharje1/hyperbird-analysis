"""Exp5: spectral pattern of a successful defense vs disease development, compared ON THE SAME LEAF.

A leaf gives one disk to each isolate. On a leaf where some isolates fail (weak disease: hyphae at 10 dpi < 25 %) and
others succeed (strong: >= 50 %), both disks start from the same tissue, so the leaf-to-leaf differences that exist
before infection cancel. Per leaf: mean of its "disease" disks minus mean of its "defense" disks.
  check   the same difference at 0 dpi (should be ~0 if the pairing removes the leaf effect)
  A       cumulative change from 0 dpi at each scan day
  B       day-to-day change (0->1, 1->2, 2->3, 3->6 per day)
Tests: one-sample t over leaves (leaf = replicate), per index, BH-FDR; spectra shown as mean ± SE over leaves.
Usage: exp5_defense_vs_disease.py DISK_MEASURES.csv SPECTRA_MEAN.csv INDICES.csv OUTDIR [--by hyphae_10dpi --strong 50 --weak 25]
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from design import TIMES

warnings.filterwarnings("ignore")
p = argparse.ArgumentParser()
p.add_argument("measures"); p.add_argument("spectra"); p.add_argument("indices"); p.add_argument("out")
p.add_argument("--by", default="hyphae_10dpi"); p.add_argument("--strong", type=float, default=50); p.add_argument("--weak", type=float, default=25)
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rep = open(out / "defense_vs_disease_report.txt", "w")


def P(*x):
    s = " ".join(str(v) for v in x); print(s); rep.write(s + "\n")


IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]
m = pd.read_csv(a.measures, dtype={"cond": str}).set_index("id")
m["cls"] = np.where(m[a.by] >= a.strong, "disease", np.where(m[a.by] < a.weak, "defense", "mid"))
k = m[m.cls != "mid"]
nb = k.groupby("leaf").cls.nunique()
leaves = nb.index[nb == 2]
k = k[k.leaf.isin(leaves)]
P(f"Leaves carrying both outcomes ({a.by}: disease >= {a.strong:g} %, defense < {a.weak:g} %): {len(leaves)}")
P(k.groupby(["group", "cls"]).agg(leaves=("leaf", "nunique"), disks=("leaf", "size"), mean_hyphae=("hyphae_10dpi", "mean"),
                                  mean_spores=("spores_10dpi", "mean")).round(1).to_string())
P("isolates on the defense side:", k[k.cls == "defense"].cond.value_counts().to_dict(), "\nisolates on the disease side:", k[k.cls == "disease"].cond.value_counts().to_dict())

d = pd.read_csv(a.indices, dtype={"cond": str}); d = d[d.id.isin(k.index)]
sp = pd.read_csv(a.spectra); wl = sp.columns[5:].astype(float).values
S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
BW = 5; wlb = wl[: len(wl) // BW * BW].reshape(-1, BW).mean(1)
binned = lambda A: A[:, : len(wl) // BW * BW].reshape(len(A), -1, BW).mean(2)
SPX = {tp: pd.DataFrame(binned(S[S.dpi == tp].iloc[:, 4:].values.astype(float)), index=S[S.dpi == tp].id.values) for tp in TIMES}
IX = {tp: d[d.dpi == tp].set_index("id")[IDX] for tp in TIMES}
tnum = {t: float(t.split()[0]) for t in TIMES}


def leafdiff(val):
    """val: DataFrame indexed by disk id -> per-leaf (disease mean - defense mean), leaves with both sides present."""
    v = val.loc[val.index.intersection(k.index)].dropna()
    g = v.groupby([k.leaf.reindex(v.index), k.cls.reindex(v.index)]).mean()
    dis, dfn = g.xs("disease", level=1), g.xs("defense", level=1)
    common = dis.index.intersection(dfn.index)
    return dis.loc[common] - dfn.loc[common]


def chg(D, t0, t1, per_day):
    ids = D[t1].index.intersection(D[t0].index)
    return (D[t1].loc[ids] - D[t0].loc[ids]) / ((tnum[t1] - tnum[t0]) if per_day else 1)


INT = [(TIMES[i], TIMES[i + 1]) for i in range(len(TIMES) - 1)]
sets = {"level at 0 dpi (check)": [(None, TIMES[0], False)],
        "A. change from 0 dpi": [(TIMES[0], t, False) for t in TIMES[1:]],
        "B. day-to-day change": [(t0, t1, True) for t0, t1 in INT]}
tcol = ["#3b6fd1", "#22a884", "#e8a202", "#d1342f"]
groups = [("all leaves with both outcomes", None), ("Karadzhandal only", "Karadzhandal")]
fig, axs = plt.subplots(len(groups), 3, figsize=(15.5, 3.7 * len(groups)), sharex=True)
rows = []
for r_, (gname, gsel) in enumerate(groups):
    lsel = lambda df: df if gsel is None else df[df.index.str.startswith(gsel + "_")]
    for c_, (sname, items) in enumerate(sets.items()):
        ax = axs[r_, c_]
        for q_, (t0, t1, pd_) in enumerate(items):
            Dl = lsel(leafdiff(SPX[t1] if t0 is None else chg(SPX, t0, t1, pd_)))
            mu, se = Dl.mean(0).values, Dl.sem(0).values
            lab = t1 if t0 is None else f"{t0.split()[0]}→{t1}" + (" /day" if pd_ and tnum[t1] - tnum[t0] > 1 else "")
            col = "#222" if t0 is None else tcol[q_]
            ax.plot(wlb, mu, color=col, lw=1.3, label=f"{lab} (n={len(Dl)} leaves)"); ax.fill_between(wlb, mu - se, mu + se, color=col, alpha=0.16, lw=0)
            Il = lsel(leafdiff(IX[t1] if t0 is None else chg(IX, t0, t1, pd_)))
            for ix in IDX:
                x = Il[ix].dropna(); t_, pv = stats.ttest_1samp(x, 0)
                rows.append(dict(leaves=gname, set=sname, interval=lab, index=ix, n_leaves=len(x), disease_minus_defense=x.mean(), se=x.sem(), t=t_, p=pv,
                                 frac_leaves_positive=(x > 0).mean()))
        ax.axhline(0, color="k", lw=0.5)
        for v in (550, 680, 720):
            ax.axvline(v, color="#bbb", lw=0.4, ls=":")
        ax.legend(fontsize=7, frameon=False); ax.tick_params(labelsize=8)
        if r_ == 0:
            ax.set_title(sname, fontsize=10)
        if c_ == 0:
            ax.set_ylabel(f"{gname}\ndisease − defense, reflectance", fontsize=9)
        if r_ == len(groups) - 1:
            ax.set_xlabel("wavelength (nm)")
fig.suptitle("Exp5 – disease development minus successful defense on the SAME leaf (mean ± SE over leaves; dotted: 550, 680, 720 nm)", fontsize=11)
fig.tight_layout(); fig.savefig(out / "defense_vs_disease_spectra.png", dpi=140); plt.close(fig)

R = pd.DataFrame(rows)
tst = (R.set != "level at 0 dpi (check)") & R.p.notna()  # NaN p (subset with < 2 leaves) would blank every q
R.loc[tst, "q"] = multipletests(R.p[tst], method="fdr_bh")[1]
R.to_csv(out / "defense_vs_disease_index_tests.csv", index=False)
P("\nCheck – difference already at 0 dpi within the same leaf (should be small):")
P(R[~tst & (R.leaves == groups[0][0])][["index", "n_leaves", "disease_minus_defense", "t", "p"]].round(4).to_string(index=False))
P(f"\nIndex tests, change in disease disks minus defense disks of the same leaf: {int((R.q < 0.05).sum())} of {int(tst.sum())} at q<0.05")
P(R[tst].sort_values("p").head(24)[["leaves", "set", "interval", "index", "n_leaves", "disease_minus_defense", "t", "p", "q", "frac_leaves_positive"]].round(4).to_string(index=False))

# index figure: all leaves, day-to-day and cumulative
fig, axs = plt.subplots(2, len(IDX), figsize=(1.9 * len(IDX), 5.2), sharex="row")
for r_, sname in enumerate(list(sets)[1:]):
    for ax, ix in zip(axs[r_], IDX):
        s = R[(R.leaves == groups[0][0]) & (R.set == sname) & (R["index"] == ix)]
        ax.bar(range(len(s)), s.disease_minus_defense, yerr=s.se, color=[("#c0392b" if v > 0 else "#2a78d6") for v in s.disease_minus_defense], capsize=2, error_kw=dict(lw=0.8))
        for j_, (q_, v, e) in enumerate(zip(s.q, s.disease_minus_defense, s.se)):
            if q_ < 0.05:
                ax.text(j_, v + np.sign(v) * e, "*", ha="center", va="bottom" if v > 0 else "top", fontsize=11)
        ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(s))); ax.set_xticklabels([x.replace(" dpi", "").replace(" /day", "") for x in s.interval], fontsize=6.5)
        ax.tick_params(axis="y", labelsize=6.5)
        if r_ == 0:
            ax.set_title(ix, fontsize=9)
    axs[r_, 0].set_ylabel(sname + "\ndisease − defense", fontsize=8)
fig.suptitle("Exp5 – index change, disease disks minus defense disks of the same leaf (mean ± SE over leaves, * q<0.05)", fontsize=10)
fig.tight_layout(); fig.savefig(out / "defense_vs_disease_indices.png", dpi=140); plt.close(fig)
rep.close()

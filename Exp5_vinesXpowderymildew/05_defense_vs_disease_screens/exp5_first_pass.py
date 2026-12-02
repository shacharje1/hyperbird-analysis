"""Exp5 first pass: index trajectories and isolate effects per accession (accession x isolate x time design, no mock).

Disk = scan position (id). Leaf = accession + leaf number; a leaf gives one disk to several isolates, so leaf is the
block (random effect / pairing unit). Change = value at each later time minus the same disk's 0 dpi value.
Tests (per index, per accession, on the 0->LAST change):
  isolate effect   mixed model  change ~ isolate + (1|leaf), likelihood-ratio test against  change ~ 1 + (1|leaf)
  IL vs B lineage  paired t-test over leaves: mean change of IL disks (258, 281, 287) minus B disks (288, 300)
BH-FDR over all index x accession tests of each kind.
Usage: exp5_first_pass.py INDICES.csv OUTDIR [--last "6 dpi"]
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

from design import TIMES

warnings.filterwarnings("ignore")
IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]
ISO = ["258", "281", "287", "288", "300", "301", "G19"]
LIN = {"258": "IL", "281": "IL", "287": "IL", "288": "B", "300": "B", "301": "?", "G19": "NY"}
ISO_COL = {"258": "#c0392b", "281": "#e67e22", "287": "#d4ac0d", "288": "#2a78d6", "300": "#4bb5c9", "301": "#7a7a7a", "G19": "#1baf7a"}

p = argparse.ArgumentParser()
p.add_argument("indices"); p.add_argument("out"); p.add_argument("--last", default=TIMES[-1])
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(a.indices, dtype={"cond": str})
d["rep"] = d.rep.astype(float).astype(int)
d["leaf"] = d.group + "_" + d.rep.astype(str)
d["t"] = d.dpi.str.extract(r"([\d.]+)").astype(float)
acc = sorted(d.group.unique())

# n per cell
n = d.pivot_table(index=["group", "cond"], columns="dpi", values="id", aggfunc="nunique").reindex(columns=TIMES)
n.to_csv(out / "n_disks.csv")

# change from each disk's own 0 dpi
base = d[d.dpi == TIMES[0]].set_index("id")[IDX]
ch = d[d.id.isin(base.index)].copy()
ch[IDX] = ch[IDX].values - base.loc[ch.id, IDX].values
ch.to_csv(out / "change_from_0dpi.csv", index=False)

# figures: trajectories of the change, one panel per accession, one line per isolate
for ix in IDX:
    fig, axs = plt.subplots(1, len(acc), figsize=(3.4 * len(acc), 3.3), sharey=True)
    for ax, g in zip(axs, acc):
        for iso in ISO:
            s = ch[(ch.group == g) & (ch.cond == iso)].groupby("t")[ix].agg(["mean", "sem"])
            ax.errorbar(s.index, s["mean"], s["sem"], color=ISO_COL[iso], marker="o", ms=3, lw=1.4, capsize=2,
                        label=f"{iso} ({LIN[iso]})")
        ax.axhline(0, color="k", lw=0.5); ax.set_title(g, fontsize=10); ax.set_xlabel("days post inoculation")
    axs[0].set_ylabel(f"change in {ix} from 0 dpi (mean ± SE)"); axs[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / f"traj_{ix.replace('*', 'star')}.png", dpi=130); plt.close(fig)

# tests on the 0 -> last change
L = ch[ch.dpi == a.last]
rows, lin_rows = [], []
for ix in IDX:
    for g in acc:
        s = L[L.group == g][["leaf", "cond", ix]].rename(columns={ix: "y"}).dropna()
        try:
            m1 = smf.mixedlm("y ~ C(cond)", s, groups=s.leaf).fit(reml=False)
            m0 = smf.mixedlm("y ~ 1", s, groups=s.leaf).fit(reml=False)
            lr = 2 * (m1.llf - m0.llf); df = s.cond.nunique() - 1; pv = stats.chi2.sf(lr, df)
        except Exception:
            lr, df, pv = np.nan, np.nan, np.nan
        means = s.groupby("cond").y.mean()
        rows.append(dict(index=ix, accession=g, n_disks=len(s), n_leaves=s.leaf.nunique(), LR=lr, df=df, p=pv,
                         sd_between_isolates=means.std(), sd_within=s.groupby("cond").y.std().mean(),
                         **{f"mean_{k}": v for k, v in means.items()}))
        w = s.assign(lin=s.cond.map(LIN)).pivot_table(index="leaf", columns="lin", values="y")
        if {"IL", "B"} <= set(w.columns):
            w = w[["IL", "B"]].dropna()
            if len(w) >= 3:
                t, pl = stats.ttest_rel(w.IL, w.B)
                lin_rows.append(dict(index=ix, accession=g, n_leaves=len(w), IL_minus_B=(w.IL - w.B).mean(),
                                     sd_diff=(w.IL - w.B).std(), t=t, p=pl))
for rws, name in ((rows, "isolate_effect"), (lin_rows, "lineage_IL_vs_B")):
    r = pd.DataFrame(rws)
    ok = r.p.notna()
    r.loc[ok, "q_BH"] = multipletests(r.p[ok], method="fdr_bh")[1]
    r.sort_values("p").to_csv(out / f"{name}_change_to_{a.last.replace(' ', '')}.csv", index=False)
    print(f"\n== {name} (0 -> {a.last}); {int((r.q_BH < 0.05).sum())} of {len(r)} tests at q<0.05")
    print(r.sort_values("p").head(12)[[c for c in r.columns if not c.startswith("mean_")]].round(4).to_string(index=False))

# accession effect at 0 dpi (baseline differences) and on the change, leaf means
lm = L.groupby(["group", "leaf"])[IDX].mean().reset_index()
print("\n== accession differences in the 0 ->", a.last, "change (Kruskal-Wallis on leaf means)")
for ix in IDX:
    h, pv = stats.kruskal(*[x[ix].dropna().values for _, x in lm.groupby("group")])
    print(f"  {ix:8s} H={h:6.1f} p={pv:.2g}   " + "  ".join(f"{g[:6]} {v:+.3f}" for g, v in lm.groupby('group')[ix].mean().items()))
print("\nn disks per accession x isolate x time -> n_disks.csv; excluded/failed rows are already dropped by compute_indices")

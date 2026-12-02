"""Exp5: screen every index (core + Zarco-Tejada 2018 Supplementary Table 1) for defense vs disease.

Per index and per measure (first-scan level, change 0->1 dpi, change 3->6 dpi, change 0->last):
  class means       resistant defense (<WEAK % hyphae at 10 dpi), resistant disease (>=STRONG %), Chardonnay disease
  AUC, p            defense vs resistant disease, Mann-Whitney (AUC > 0.5: higher in disease)
  rho_cell          Spearman with hyphae at 10 dpi inside accession x isolate (both centred on the cell mean):
                    same isolate and scan block, different leaves. Resistant vines, all disks. Also for spores.
  rho_leaf_no258    Spearman with hyphae inside the leaf (centred on the leaf mean), isolate 258 left out.
q = Benjamini-Hochberg over all index x measure tests of the same kind.
Usage: exp5_index_screen.py DISK_MEASURES.csv INDICES.csv OUTDIR [--strong 50 --weak 25]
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

from compute_indices import CORE, EXTRA, FAMILY
from design import TIMES

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("meas"); ap.add_argument("indices"); ap.add_argument("out")
ap.add_argument("--strong", type=float, default=50); ap.add_argument("--weak", type=float, default=25)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
IDX = CORE + EXTRA
m = pd.read_csv(a.meas, dtype={"cond": str}).set_index("id")
d = pd.read_csv(a.indices, dtype={"cond": str}); d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
W = d.pivot(index="id", columns="dpi", values=IDX)
res = m.group != "Chardonnay"
cls = pd.Series(np.where(res & (m.hyphae_10dpi < a.weak), "defense", np.where(res & (m.hyphae_10dpi >= a.strong), "disease",
                np.where(~res & (m.hyphae_10dpi >= a.strong), "chard", ""))), index=m.index)
t0, t1, t3, tl = TIMES[0], TIMES[1], "3 dpi", TIMES[-1]
MEAS = {f"level {t0}": lambda ix: W[(ix, t0)], f"change {t0}->{t1}": lambda ix: W[(ix, t1)] - W[(ix, t0)],
        f"change {t3}->{tl}": lambda ix: W[(ix, tl)] - W[(ix, t3)], f"change {t0}->{tl}": lambda ix: W[(ix, tl)] - W[(ix, t0)]}


def centred_rho(v, y, by, keep):
    f = pd.DataFrame({"v": v, "y": y}).join(by).loc[keep].dropna()
    g = f.groupby(list(by.columns))
    c = f[["v", "y"]] - g[["v", "y"]].transform("mean")
    c = c[g.v.transform("size") >= 3]
    if len(c) < 10:
        return np.nan, np.nan, len(c)
    r, p = stats.spearmanr(c.v, c.y); return r, p, len(c)


rows = []
for ix in IDX:
    for mname, fn in MEAS.items():
        v = fn(ix).reindex(m.index)
        x, y, z = v[cls == "defense"].dropna(), v[cls == "disease"].dropna(), v[cls == "chard"].dropna()
        u, p = stats.mannwhitneyu(y, x)
        sd = np.sqrt((x.var() + y.var()) / 2)
        rc, pc, nc = centred_rho(v, m.hyphae_10dpi, m[["group", "cond"]], res)
        rs, ps, _ = centred_rho(v, m.spores_10dpi, m[["group", "cond"]], res)
        rl, pl, nl = centred_rho(v, m.hyphae_10dpi, m[["group", "leaf"]], res & (m.cond != "258"))
        rows.append(dict(index=ix, family=FAMILY[ix], source="core" if ix in CORE else "table", measure=mname,
                         defense=x.mean(), disease=y.mean(), chardonnay=z.mean(), n_def=len(x), n_dis=len(y),
                         d=(y.mean() - x.mean()) / sd, auc=u / (len(x) * len(y)), p=p,
                         rho_cell_hyphae=rc, p_cell_hyphae=pc, rho_cell_spores=rs, p_cell_spores=ps, n_cell=nc,
                         rho_leaf_no258=rl, p_leaf_no258=pl, n_leaf=nl))
R = pd.DataFrame(rows)
for c in ("p", "p_cell_hyphae", "p_cell_spores", "p_leaf_no258"):
    ok = R[c].notna(); R.loc[ok, c.replace("p", "q", 1)] = multipletests(R.loc[ok, c], method="fdr_bh")[1]
R.to_csv(out / "index_screen.csv", index=False)

with open(out / "index_screen_report.txt", "w") as f:
    def P(*x):
        s = " ".join(str(v) for v in x); print(s); f.write(s + "\n")
    P(f"{len(IDX)} indices x {len(MEAS)} measures; defense n={int((cls == 'defense').sum())}, resistant disease n={int((cls == 'disease').sum())}")
    cols = ["index", "family", "defense", "disease", "chardonnay", "d", "auc", "q", "rho_cell_hyphae", "q_cell_hyphae", "rho_cell_spores", "rho_leaf_no258", "q_leaf_no258"]
    for mname in MEAS:
        q = R[R.measure == mname]
        P(f"\n=== {mname}: {(q.q < 0.05).sum()} of {len(q)} differ defense vs disease (q<0.05); "
          f"{(q.q_cell_hyphae < 0.05).sum()} hold inside accession x isolate; {(q.q_leaf_no258 < 0.05).sum()} hold inside the leaf without 258")
        P("top 12 by |rho| inside accession x isolate")
        P(q.reindex(q.rho_cell_hyphae.abs().sort_values(ascending=False).index)[cols].head(12).round(4).to_string(index=False))
        P("core indices"); P(q[q.source == "core"][cols].round(4).to_string(index=False))

order = R[R.measure == f"level {t0}"].set_index("index").rho_cell_hyphae.sort_values().index
fig, axs = plt.subplots(1, 2, figsize=(9.5, 15), sharey=True)
for ax, col, ttl in ((axs[0], "rho_cell_hyphae", "Spearman ρ with hyphae at 10 dpi\ninside accession × isolate"),
                     (axs[1], "rho_leaf_no258", "Spearman ρ with hyphae at 10 dpi\ninside the leaf, without 258")):
    M = R.pivot(index="index", columns="measure", values=col).loc[order, list(MEAS)]
    Q = R.pivot(index="index", columns="measure", values=col.replace("rho", "q").replace("q_cell_hyphae", "q_cell_hyphae")).loc[order, list(MEAS)] if col == "rho_cell_hyphae" \
        else R.pivot(index="index", columns="measure", values="q_leaf_no258").loc[order, list(MEAS)]
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if Q.values[i, j] < 0.05:
                ax.text(j, i, f"{M.values[i, j]:+.2f}", ha="center", va="center", fontsize=6)
    ax.set_xticks(range(len(MEAS))); ax.set_xticklabels(list(MEAS), rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{i}{' *' if i in CORE else ''}" for i in order], fontsize=7); ax.set_title(ttl, fontsize=9)
fig.colorbar(im, ax=axs, shrink=0.4, label="ρ (number shown where q < 0.05)")
fig.suptitle("Exp5 – all indices against hyphae at 10 dpi, resistant vines (* = core index)", fontsize=11)
fig.savefig(out / "index_screen.png", dpi=140, bbox_inches="tight"); plt.close(fig)

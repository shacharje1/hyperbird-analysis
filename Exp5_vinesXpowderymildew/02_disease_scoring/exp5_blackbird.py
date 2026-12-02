"""Exp5: Blackbird resistance measures (hyphae, spores) per accession x isolate, and their link to the HyperBird spectra.

Blackbird % = 100 * infected patches / (infected + clear patches). Two networks: hyphae (Hyphal2019Net2) and spores
(SporeNet3). Disk = scan position id (identical in Blackbird and HyperBird sample names).
Measures per disk: hyphae at 6 and 10 dpi, hyphae AUDPC (1-10 dpi, % x days), spores at 10 dpi, spore AUDPC,
sporulation ratio = spores / hyphae at 10 dpi (only where hyphae >= 10 %), first day from which spores stay >= 5 %.
Part 1  figures + tables of the measures, isolate effect per accession (mixed model, leaf random), IL vs B lineage (leaf-paired)
Part 2  spectra vs Blackbird: index change (0->t) vs measures (Spearman, all disks / within accession / within leaf),
        per-wavelength correlation, PLS prediction with leaf-grouped CV
Usage: exp5_blackbird.py BLACKBIRD_LONG.csv SPECTRA_MEAN.csv INDICES.csv OUTDIR
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from statsmodels.stats.multitest import multipletests

from design import TIMES

warnings.filterwarnings("ignore")
ISO = ["258", "281", "287", "288", "300", "301", "G19"]
LIN = {"258": "IL", "281": "IL", "287": "IL", "288": "B", "300": "B", "301": "?", "G19": "NY"}
ICOL = {"258": "#c0392b", "281": "#e67e22", "287": "#d4ac0d", "288": "#2a78d6", "300": "#4bb5c9", "301": "#7a7a7a", "G19": "#1baf7a"}
IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]
bb_csv, sp_csv, ix_csv, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
rep = open(out / "blackbird_report.txt", "w")


def P(*a):
    s = " ".join(str(x) for x in a); print(s); rep.write(s + "\n")


b = pd.read_csv(bb_csv, dtype={"cond": str})
b["p"] = 100 * b.inf / (b.inf + b.clr)
b["leaf"] = b.group + "_" + b.rep.astype(str)
acc = sorted(b.group.unique())
W = b.pivot_table(index="id", columns=["kind", "dpi"], values="p")
days = sorted(b.dpi.unique())
info = b.drop_duplicates("id").set_index("id")[["group", "cond", "leaf"]]
full = W[("hyphae", 10)].notna()
m = info[full.reindex(info.index).fillna(False)].copy()
trap = lambda k: np.trapezoid(W.loc[m.index, k][days].values, days, axis=1)
m["hyphae_6dpi"] = W.loc[m.index, ("hyphae", 6)]
m["hyphae_10dpi"] = W.loc[m.index, ("hyphae", 10)]
m["hyphae_AUDPC"] = trap("hyphae")
m["spores_10dpi"] = W.loc[m.index, ("spores", 10)]
m["spores_AUDPC"] = trap("spores")
m["spor_ratio"] = np.where(m.hyphae_10dpi >= 10, m.spores_10dpi / m.hyphae_10dpi, np.nan)
sp5 = (W.loc[m.index, "spores"][days] >= 5)
stay = sp5.iloc[:, ::-1].cummin(axis=1).iloc[:, ::-1]  # >= 5 % on that day and every later day (ignores early false detections)
m["first_spore_day"] = np.where(stay.any(axis=1), stay.idxmax(axis=1), np.nan)
m.to_csv(out / "disk_measures.csv")
MEAS = ["hyphae_6dpi", "hyphae_10dpi", "hyphae_AUDPC", "spores_10dpi", "spores_AUDPC", "spor_ratio", "first_spore_day"]
P(f"Disks with a full Blackbird series to 10 dpi: {len(m)} of {len(info)} (the rest were removed before 6 dpi)")

# ---------- Part 1
fig, axs = plt.subplots(2, len(acc), figsize=(3.3 * len(acc), 5.6), sharex=True, sharey="row")
for r_, kind in enumerate(("hyphae", "spores")):
    for ax, g in zip(axs[r_], acc):
        for iso in ISO:
            ids = info.index[(info.group == g) & (info.cond == iso)]
            x = W.loc[W.index.intersection(ids), kind][days]
            ax.errorbar(days, x.mean(), x.sem(), color=ICOL[iso], marker="o", ms=2.5, lw=1.3, capsize=1.5, label=f"{iso} ({LIN[iso]})")
        if r_ == 0:
            ax.set_title(g, fontsize=10)
        else:
            ax.set_xlabel("days post inoculation")
    axs[r_, 0].set_ylabel(f"{kind}, % of patches")
axs[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Exp5 Blackbird: hyphal growth (top) and sporulation (bottom) for every accession × isolate", fontsize=11)
fig.tight_layout(); fig.savefig(out / "bb_timecourses.png", dpi=140); plt.close(fig)

gm = m.groupby(["group", "cond"])[MEAS].mean()
gn = m.groupby(["group", "cond"]).size()
gm.assign(n=gn).round(2).to_csv(out / "accession_x_isolate_means.csv")
show = ["hyphae_10dpi", "hyphae_AUDPC", "spores_10dpi", "spor_ratio", "first_spore_day"]
ttl = ["hyphae at 10 dpi (%)", "hyphae AUDPC (%·days)", "spores at 10 dpi (%)", "spores / hyphae at 10 dpi", "first day spores stay ≥5 %"]
fig, axs = plt.subplots(1, len(show), figsize=(3.5 * len(show), 3.4))
for ax, k, t in zip(axs, show, ttl):
    Z = gm[k].unstack("cond").reindex(index=acc, columns=ISO)
    im = ax.imshow(Z.values, cmap="viridis_r" if k == "first_spore_day" else "magma_r", aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z.values[i, j]
            if not np.isnan(v):
                dark = (v - np.nanmin(Z.values)) / (np.nanmax(Z.values) - np.nanmin(Z.values) + 1e-9) > 0.55
                if k == "first_spore_day":
                    dark = not dark
                ax.text(j, i, f"{v:.2f}" if k == "spor_ratio" else f"{v:.0f}" if k != "first_spore_day" else f"{v:.1f}",
                        ha="center", va="center", fontsize=7, color="w" if dark else "k")
    ax.set_xticks(range(len(ISO))); ax.set_xticklabels([f"{i}\n{LIN[i]}" for i in ISO], fontsize=7)
    ax.set_yticks(range(len(acc))); ax.set_yticklabels(acc if ax is axs[0] else [], fontsize=8); ax.set_title(t, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
fig.suptitle("Exp5 Blackbird: resistance and sporulation measures, mean per accession × isolate", fontsize=11)
fig.tight_layout(); fig.savefig(out / "bb_heatmaps.png", dpi=140); plt.close(fig)

P("\nAccession means (all isolates):"); P(m.groupby("group")[MEAS].mean().round(2).to_string())
P("\nIsolate means (all accessions):"); P(m.groupby("cond")[MEAS].mean().reindex(ISO).round(2).to_string())


def lrt(s, y, f1, f0):
    s = s[["leaf", "group", "cond", y]].rename(columns={y: "y"}).dropna()
    try:
        m1 = smf.mixedlm(f1, s, groups=s.leaf).fit(reml=False); m0 = smf.mixedlm(f0, s, groups=s.leaf).fit(reml=False)
        return stats.chi2.sf(2 * (m1.llf - m0.llf), m1.df_modelwc - m0.df_modelwc)
    except Exception:
        return np.nan


P("\nMixed models (leaf = random effect), likelihood-ratio p:")
for y in MEAS:
    P(f"  {y:16s} accession p={lrt(m, y, 'y ~ C(group) + C(cond)', 'y ~ C(cond)'):.2g}   isolate p={lrt(m, y, 'y ~ C(group) + C(cond)', 'y ~ C(group)'):.2g}"
      f"   accession x isolate p={lrt(m, y, 'y ~ C(group) * C(cond)', 'y ~ C(group) + C(cond)'):.2g}")
rows = []
for y in ["hyphae_10dpi", "hyphae_AUDPC", "spores_10dpi", "spor_ratio"]:
    for g in acc:
        s = m[m.group == g]
        w = s.assign(lin=s.cond.map(LIN)).pivot_table(index="leaf", columns="lin", values=y)
        r = dict(measure=y, accession=g, isolate_p=lrt(s, y, "y ~ C(cond)", "y ~ 1"))
        if {"IL", "B"} <= set(w.columns) and len(w[["IL", "B"]].dropna()) >= 3:
            ww = w[["IL", "B"]].dropna(); r.update(IL=ww.IL.mean(), B=ww.B.mean(), IL_vs_B_p=stats.ttest_rel(ww.IL, ww.B)[1], n_leaves=len(ww))
        if "NY" in w.columns:
            r.update(G19=w.NY.mean())
        rows.append(r)
R = pd.DataFrame(rows)
for c in ("isolate_p", "IL_vs_B_p"):
    ok = R[c].notna(); R.loc[ok, c.replace("_p", "_q")] = multipletests(R.loc[ok, c], method="fdr_bh")[1]
R.to_csv(out / "isolate_and_lineage_tests.csv", index=False)
P("\nPer accession: isolate effect and IL (258, 281, 287) vs B (288, 300) lineage, leaf-paired:")
P(R.round(4).to_string(index=False))

# ---------- Part 2
d = pd.read_csv(ix_csv, dtype={"cond": str})
d["t"] = d.dpi.str.extract(r"([\d.]+)").astype(float)
b0 = d[d.dpi == TIMES[0]].set_index("id")[IDX]
ch = d[d.id.isin(b0.index)].copy(); ch[IDX] = ch[IDX].values - b0.loc[ch.id, IDX].values
tg = ["hyphae_6dpi", "hyphae_10dpi", "spores_10dpi", "spor_ratio"]


def cen(df, by):
    return df - df.groupby(by).transform("mean")


rows = []
for tp in TIMES[1:]:
    c = ch[ch.dpi == tp].set_index("id")[IDX].join(m, how="inner")
    for ix in IDX:
        for y in tg:
            s = c[[ix, y, "group", "leaf"]].dropna()
            r_all = stats.spearmanr(s[ix], s[y])
            ca = cen(s[[ix, y]], s.group); r_acc = stats.spearmanr(ca[ix], ca[y])
            cl = cen(s[[ix, y]], s.leaf); r_leaf = stats.spearmanr(cl[ix], cl[y])
            rows.append(dict(time=tp, index=ix, measure=y, n=len(s), rho_all=r_all[0], rho_within_accession=r_acc[0],
                             p_within_accession=r_acc[1], rho_within_leaf=r_leaf[0], p_within_leaf=r_leaf[1]))
C = pd.DataFrame(rows); C["q_within_leaf"] = multipletests(C.p_within_leaf, method="fdr_bh")[1]
C.to_csv(out / "index_change_vs_blackbird.csv", index=False)
P("\nIndex change (0 -> t) vs Blackbird, strongest within-leaf correlations (different isolates on the same leaf):")
P(C.reindex(C.rho_within_leaf.abs().sort_values(ascending=False).index).head(14).round(3).to_string(index=False))
P("\nWithin-leaf Spearman rho, index change vs measure, by scan day (q<0.05 marked *):")
for y in tg:
    pv = C[C.measure == y].pivot(index="index", columns="time", values="rho_within_leaf").reindex(index=IDX, columns=TIMES[1:])
    qv = C[C.measure == y].pivot(index="index", columns="time", values="q_within_leaf").reindex(index=IDX, columns=TIMES[1:])
    P(f"  -- {y}"); P((pv.round(2).astype(str) + np.where(qv < 0.05, "*", " ")).to_string())

# per-wavelength correlation and PLS
sp = pd.read_csv(sp_csv, dtype={"cond": str})
wl = sp.columns[5:].astype(float).values
S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
X0 = S[S.dpi == TIMES[0]].set_index("id").iloc[:, 3:]


def change(tp):
    X1 = S[S.dpi == tp].set_index("id").iloc[:, 3:]
    ids = X1.index.intersection(X0.index).intersection(m.index)
    return ids, X1.loc[ids].values.astype(float) - X0.loc[ids].values.astype(float)


fig, axs = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
tc = dict(zip(TIMES[1:], ["#3b6fd1", "#22a884", "#e8a202", "#d1342f"]))
for ax, y in zip(axs, ["hyphae_10dpi", "spores_10dpi", "spor_ratio"]):
    for tp in TIMES[1:]:
        ids, D = change(tp); mm = m.loc[ids]; ok = mm[y].notna().values
        Dl = D[ok] - pd.DataFrame(D[ok]).groupby(mm.leaf.values[ok]).transform("mean").values
        yl = (mm[y][ok] - mm[y][ok].groupby(mm.leaf[ok]).transform("mean")).values
        rho = np.array([stats.spearmanr(Dl[:, k], yl)[0] for k in range(0, D.shape[1], 5)])
        ax.plot(wl[::5], rho, color=tc[tp], lw=1.2, label=f"0→{tp}")
    ax.axhline(0, color="k", lw=0.5); ax.set_title(y.replace("_", " "), fontsize=10); ax.set_xlabel("wavelength (nm)")
axs[0].set_ylabel("within-leaf Spearman ρ:\nreflectance change vs Blackbird"); axs[0].legend(fontsize=7, frameon=False)
fig.suptitle("Where in the spectrum does the change track mildew? (isolates compared on the same leaf)", fontsize=10)
fig.tight_layout(); fig.savefig(out / "spectrum_vs_blackbird.png", dpi=140); plt.close(fig)

P("\nPLS prediction of Blackbird from the spectral change 0 -> t (10-nm bins, 5 components, folds = whole leaves).")
P("   rho_all = Spearman of CV prediction vs truth over all disks; rho_within_acc = after removing accession means from both")
edges = np.arange(400, 900, 10)
for y in ["hyphae_10dpi", "spores_10dpi"]:
    for tp in TIMES[1:]:
        ids, D = change(tp); mm = m.loc[ids]
        Xb = np.column_stack([D[:, (wl >= e) & (wl < e + 10)].mean(1) for e in edges])
        yy = np.log1p(mm[y].values)
        pr = cross_val_predict(PLSRegression(5), Xb, yy, groups=mm.leaf.values, cv=GroupKFold(8)).ravel()
        pa = pd.Series(pr, index=ids); ya = pd.Series(yy, index=ids)
        rw = stats.spearmanr(pa - pa.groupby(mm.group).transform("mean"), ya - ya.groupby(mm.group).transform("mean"))
        P(f"   {y:13s} from 0->{tp}: n={len(ids)}  rho_all={stats.spearmanr(pr, yy)[0]:+.2f}   rho_within_acc={rw[0]:+.2f} (p={rw[1]:.2g})")
rep.close()

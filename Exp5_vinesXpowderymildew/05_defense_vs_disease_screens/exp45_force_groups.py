"""Forced (unsupervised) grouping of the disks on each scan day, then: what do the groups correspond to?

For each experiment x scan day x input (level on that day, or change from 0 dpi) x scope (all disks, or one genotype):
  features = reflectance 10-nm bins 420-890 nm + spectrum slope bins + every pipeline index, each standardized,
  PCA to the components explaining 90 % of variance, then k-means with k = 2 and k = 3 (50 starts).
  Agreement check: Ward clustering on the same PCs, adjusted Rand index vs k-means.
What the groups match (association with the cluster label):
  categorical: genotype, isolate, leaf, leaf number, class at 10 dpi (defended/diseased/mid), Chardonnay vs resistant -> Cramer's V
  continuous : hyphae 6 / 10 dpi, spores 10 dpi, progress rate, tray position (scan order), curl (frac_offangle), disk area,
               pale area (lesion_frac) -> eta squared (share of variance explained by the groups), Kruskal p
  separating features: the indices / bands with the largest standardized difference between groups.
Out: assoc.csv, separators.csv, labels.csv, fig_assoc_all.png, fig_assoc_genotype.png, fig_cluster_spectra.png
Usage: exp45_force_groups.py OUT [EXP5_RESULTS_DIRNAME]
"""
import sys, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")
SA = Path("/path/to/analysis")
E5 = sys.argv[2] if len(sys.argv) > 2 else "results_2026-12-01"
EXP = {"Exp4": SA / "Exp4_analysis/exp4_pipeline/results", "Exp5": SA / "Exp5_analysis/exp5_pipeline" / E5}
VINES = ["Chardonnay", "Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash"]
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]
GEOM = ["tissue_px", "folded", "circle_fill", "frac_offangle"]
DROP = {"folder", "name", "group", "cond", "rep", "series", "id", "dpi", "session"} | set(GEOM) | {"lesion_frac"}
CAT = {"genotype": "group", "isolate": "cond", "leaf": "leaf", "leaf number": "rep", "class 10 dpi": "cls", "Chardonnay vs resistant": "chard"}
CON = {"hyphae 6 dpi": "hyphae_6dpi", "hyphae 10 dpi": "hyphae_10dpi", "spores 10 dpi": "spores_10dpi", "progress rate": "rate",
       "tray position": "id", "curl": "frac_offangle", "disk area": "tissue_px", "pale area": "lesion_frac"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
GCOL = ["#2a78d6", "#eb6834", "#1baf7a"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def load(root):
    m = pd.read_csv(root / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    b = pd.read_csv(root / "blackbird/blackbird_long.csv"); b = b[b.kind == "hyphae"].dropna(subset=["pct"])
    m["rate"] = b.groupby("id").apply(lambda g: np.polyfit(g.dpi, g.pct, 1)[0] if g.dpi.nunique() >= 5 else np.nan).reindex(m.index)
    m["cls"] = np.where(m.hyphae_10dpi >= 50, "diseased", np.where(m.hyphae_10dpi < 25, "defended", "mid"))
    m["chard"] = np.where(m.group == "Chardonnay", "Chardonnay", "resistant")
    m["rep"] = m.leaf.str.split("_").str[-1]
    d = pd.read_csv(root / "pixel/indices.csv", dtype={"cond": str}); d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(root / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    keep = (wl >= 420) & (wl <= 890); R = S.iloc[:, 4:].values.astype(float)[:, keep]; w = wl[keep]
    edges = np.arange(420, 891, 10); cen = edges[:-1] + 5
    B = np.column_stack([R[:, (w >= a) & (w < a + 10)].mean(1) for a in edges[:-1]])
    Dv = np.gradient(B, cen, axis=1) * 100
    icol = [c for c in d.columns if c not in DROP and pd.api.types.is_numeric_dtype(d[c])]
    F, G = {}, {}
    for t in T:
        s = (S.dpi == t).values
        F[t] = pd.concat([d[d.dpi == t].set_index("id")[icol],
                          pd.DataFrame(B[s], index=S.id[s].values, columns=[f"R{int(c)}" for c in cen]),
                          pd.DataFrame(Dv[s], index=S.id[s].values, columns=[f"dR{int(c)}" for c in cen])], axis=1)
        G[t] = d[d.dpi == t].set_index("id")[GEOM + ["lesion_frac"]]
    return m, F, G, cen


def _v(ai, bi, na, nb):
    n = len(ai); tab = np.bincount(ai * nb + bi, minlength=na * nb).reshape(na, nb).astype(float)
    tab = tab[tab.sum(1) > 0][:, tab.sum(0) > 0]; r, c = tab.shape
    if r < 2 or c < 2: return np.nan
    e = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / n
    phi2 = ((tab - e) ** 2 / e).sum() / n
    # bias-corrected Cramer's V (Bergsma 2013)
    phi2c = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1)); rc = r - (r - 1) ** 2 / (n - 1); cc = c - (c - 1) ** 2 / (n - 1)
    return np.sqrt(phi2c / max(min(rc - 1, cc - 1), 1e-9))


RNG = np.random.default_rng(0)


def cramers_v(a, b, nperm=300):
    ai = pd.factorize(pd.Series(a))[0]; bi = pd.factorize(pd.Series(b))[0]
    na, nb = ai.max() + 1, bi.max() + 1
    v = _v(ai, bi, na, nb)
    if not np.isfinite(v): return np.nan, np.nan
    null = np.array([_v(RNG.permutation(ai), bi, na, nb) for _ in range(nperm)])
    return v, (1 + np.sum(null >= v)) / (nperm + 1)


def eta2(lab, y):
    ok = np.isfinite(y); lab, y = lab[ok], y[ok]
    if len(np.unique(lab)) < 2: return np.nan, np.nan
    gm = y.mean(); ssb = sum(((y[lab == g].mean() - gm) ** 2) * (lab == g).sum() for g in np.unique(lab))
    groups = [y[lab == g] for g in np.unique(lab)]
    return ssb / ((y - gm) ** 2).sum(), stats.kruskal(*groups).pvalue


A, SEP, LAB, PROF = [], [], [], []
for e, root in EXP.items():
    m, F, G, cen = load(root)
    for t in T:
        for inp in ("level", "change"):
            if inp == "change" and t == "0 dpi": continue
            X = F[t] if inp == "level" else (F[t] - F["0 dpi"]).dropna(how="all")
            X = X.dropna(axis=1, thresh=int(0.9 * len(X))).dropna()
            X = X.loc[:, X.std() > 0]
            for scope in ["all"] + VINES:
                ids = X.index if scope == "all" else X.index.intersection(m.index[m.group == scope])
                if len(ids) < 20: continue
                Z = (X.loc[ids] - X.loc[ids].mean()) / X.loc[ids].std()
                pca = PCA().fit(Z.values); nc = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.90) + 1)
                P = PCA(nc).fit_transform(Z.values)
                meta = m.loc[ids].copy(); meta = meta.join(G[t].loc[G[t].index.intersection(ids)], rsuffix="_g")
                meta["id"] = meta.index.values
                for k in (2, 3):
                    km = KMeans(k, n_init=50, random_state=0).fit(P); lab = km.labels_
                    # order labels by size, largest = 0
                    order = pd.Series(lab).value_counts().index.tolist(); lab = np.array([order.index(l) for l in lab])
                    ward = AgglomerativeClustering(k, linkage="ward").fit(P).labels_
                    base = dict(exp=e, dpi=t, input=inp, scope=scope, k=k, n=len(ids), n_pc=nc,
                                sizes="/".join(str((lab == g).sum()) for g in range(k)), ari_ward=adjusted_rand_score(lab, ward))
                    for nm, col in CAT.items():
                        if scope != "all" and nm in ("genotype", "Chardonnay vs resistant"): continue
                        v, p = cramers_v(lab, meta[col].astype(str).values); A.append({**base, "variable": nm, "type": "categorical", "stat": v, "p": p})
                    for nm, col in CON.items():
                        y = meta[col].values.astype(float) if col in meta else np.full(len(lab), np.nan)
                        v, p = eta2(lab, y); A.append({**base, "variable": nm, "type": "continuous", "stat": v, "p": p})
                    # separating features: standardized mean difference between the two largest groups
                    a_, b_ = Z.values[lab == 0], Z.values[lab == 1]
                    dd = (a_.mean(0) - b_.mean(0))
                    o = np.argsort(-np.abs(dd))[:12]
                    SEP += [{**base, "rank": r + 1, "feature": Z.columns[j], "group1_minus_group0_sd": -dd[j]} for r, j in enumerate(o)]
                    LAB += [dict(exp=e, dpi=t, input=inp, scope=scope, k=k, id=i, cluster=l) for i, l in zip(ids, lab)]
                    if scope == "all" and inp == "level":
                        bands = [f"R{int(c)}" for c in cen]
                        for g in range(k):
                            PROF.append(dict(exp=e, dpi=t, k=k, cluster=g, n=int((lab == g).sum()), **dict(zip([str(int(c)) for c in cen], X.loc[ids, bands].values[lab == g].mean(0)))))
    print(e, "done", flush=True)
A = pd.DataFrame(A); A.to_csv(out / "assoc.csv", index=False)
pd.DataFrame(SEP).to_csv(out / "separators.csv", index=False)
pd.DataFrame(LAB).to_csv(out / "labels.csv", index=False)
PR = pd.DataFrame(PROF); PR.to_csv(out / "cluster_mean_spectra.csv", index=False)

# ---------- figure: associations, all disks
VARS = list(CAT) + list(CON)
def heat(ax, x, cols, title):
    Z = np.array([[x[(x.variable == v) & (x.col == c)].stat.mean() for c in cols] for v in VARS])
    Pv = np.array([[x[(x.variable == v) & (x.col == c)].p.mean() for c in cols] for v in VARS])
    ax.imshow(np.nan_to_num(Z), cmap="Greys", vmin=0, vmax=1, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]):
                ax.text(j, i, f"{Z[i, j]:.2f}{'*' if Pv[i, j] < 0.005 else ''}", ha="center", va="center", fontsize=6.4, color=SURF if Z[i, j] > 0.55 else INK)
    ax.set_yticks(range(len(VARS))); ax.set_yticklabels(VARS, fontsize=8); ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7, rotation=90)
    ax.axhline(len(CAT) - 0.5, color=SURF, lw=3); ax.set_title(title, loc="left"); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)

fig, axs = plt.subplots(2, 2, figsize=(16, 11))
for i, e in enumerate(EXP):
    for j, inp in enumerate(("level", "change")):
        x = A[(A.exp == e) & (A.scope == "all") & (A.input == inp)].copy(); x["col"] = x.dpi + " k" + x.k.astype(str)
        cols = [f"{t} k{k}" for t in (T if inp == "level" else T[1:]) for k in (2, 3)]
        heat(axs[i, j], x, cols, f"{e} · all disks · {'level on the day' if inp == 'level' else 'change from 0 dpi'}")
fig.suptitle("Forced 2 / 3 groups from the spectra on each scan day: how strongly do the groups match each variable?", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.text(0.01, 0.005, "Bias-corrected Cramér's V (categorical, top block; 0 = no better than random groups) or η² = share of the variable's variance explained by the groups (continuous, bottom block). 1 = groups match it exactly. * p < 0.005 (permutation for categorical, Kruskal for continuous).",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(out / "fig_assoc_all.png", dpi=140); plt.close(fig)

# ---------- figure: inside each genotype, k = 2, level and change
fig, axs = plt.subplots(2, 2, figsize=(17, 11))
for i, e in enumerate(EXP):
    for j, inp in enumerate(("level", "change")):
        x = A[(A.exp == e) & (A.scope != "all") & (A.input == inp) & (A.k == 2)].copy(); x["col"] = x.scope.str[:8] + " " + x.dpi
        cols = [f"{v[:8]} {t}" for v in VINES for t in (T if inp == "level" else T[1:])]
        heat(axs[i, j], x, cols, f"{e} · inside each genotype, 2 groups · {'level' if inp == 'level' else 'change from 0 dpi'}")
fig.suptitle("Inside each genotype: what do the 2 forced groups match, on each scan day?", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out / "fig_assoc_genotype.png", dpi=130); plt.close(fig)

# ---------- figure: cluster mean spectra, all disks, k = 2 and 3, level
fig, axs = plt.subplots(2, 5, figsize=(18, 6.5), sharex=True, sharey=True)
for i, e in enumerate(EXP):
    for j, t in enumerate(T):
        ax = axs[i, j]
        for k, ls in ((2, "-"), (3, ":")):
            x = PR[(PR.exp == e) & (PR.dpi == t) & (PR.k == k)]
            for _, r in x.iterrows():
                ax.plot(cen, r[[str(int(c)) for c in cen]].values.astype(float), color=GCOL[int(r.cluster)], ls=ls, lw=1.6 if k == 2 else 1.2,
                        label=f"k={k} g{int(r.cluster)} (n={int(r.n)})")
        ax.set_title(f"{e} · {t}", loc="left", fontsize=9.5); ax.legend(fontsize=6.3, loc="upper left")
        if i == 1: ax.set_xlabel("wavelength (nm)")
    axs[i, 0].set_ylabel("mean reflectance")
fig.suptitle("Mean spectrum of each forced group, all disks (solid k = 2, dotted k = 3)", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out / "fig_cluster_spectra.png", dpi=140); plt.close(fig)

# ---------- console summary
pd.set_option("display.width", 250)
for e in EXP:
    for inp in ("level", "change"):
        for scope in ["all"] + VINES:
            x = A[(A.exp == e) & (A.input == inp) & (A.scope == scope)]
            if not len(x): continue
            rows = []
            for (t, k), g in x.groupby(["dpi", "k"]):
                g = g.sort_values("stat", ascending=False)
                rows.append(f"{t} k{k} [{g.sizes.iloc[0]}, ARI {g.ari_ward.iloc[0]:.2f}]: " + ", ".join(f"{r.variable} {r.stat:.2f}" for r in g.head(3).itertuples()))
            print(f"\n== {e} {inp} {scope}\n  " + "\n  ".join(rows))
print("ok")

"""Is there real group structure, and does it persist? (statistics only, no interpretation)

1. Structure: for each feature set (spectra / spectral shape SNV / indices at each time point), the best Ward
   silhouette (k = 2..6) is compared with the same procedure on 500 data sets drawn from a single Gaussian with
   the same variance along each principal component (= same spread, no groups). p = fraction of null >= observed.
2. Persistence: adjusted Rand index (ARI) between the partition at the first time point and every later one,
   and between consecutive time points (disks present at both), with p from 2000 random relabellings.
Reads OUTDIR/group_membership.csv written by group_disks.py; rebuilds the feature sets the same way.
Usage: group_significance.py SPECTRA.csv INDICES.csv GROUPS_DIR [--exclude ThompsonSeedless] [--wl-max 750] [--nsim 500]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]


def best_sil(S, kmax=6):
    L = linkage(S, "ward")
    sil = {k: silhouette_score(S, fcluster(L, k, "maxclust")) for k in range(2, min(kmax, len(S) - 1) + 1)}
    k = max(sil, key=sil.get)
    return sil[k], k


def main(a):
    gd = Path(a.groups)
    ind = pd.read_csv(a.indices)
    sp = pd.read_csv(a.spectra).merge(ind[["folder", "name", "dpi"]], on=["folder", "name"])
    wcols = [c for c in sp.columns if c.replace(".", "", 1).isdigit()]
    wl = np.array(wcols, float); sel = (wl >= 420) & (wl <= a.wl_max)
    X = sp[wcols].to_numpy(float)[:, sel]; w = wl[sel]
    b = np.digitize(w, np.arange(420, a.wl_max + 10, 10)) - 1
    Xb = np.stack([X[:, b == k].mean(1) for k in np.unique(b)], 1)
    for df in (sp, ind):
        df["disk"] = df["name"].str.split("_", n=1).str[1].str.replace("sKarad_", "", regex=False)
        df["t"] = df["dpi"].str.extract(r"([\d.]+)")[0].astype(float)
    times = sorted(sp.t.unique())
    rng = np.random.default_rng(0)
    rows = []
    for t in times:
        m = (sp.t == t).to_numpy() & ~sp.disk.str.contains(a.exclude).to_numpy()
        R = Xb[m]
        mi = (ind.t == t).to_numpy() & ~ind.disk.str.contains(a.exclude).to_numpy()
        I = ind.loc[mi, IDX].to_numpy(float)
        for kind, F in (("spectra", R - R.mean(0)),
                        ("shape (SNV)", (lambda Z: Z - Z.mean(0))((R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True))),
                        ("indices", (I - I.mean(0)) / I.std(0))):
            p_ = PCA().fit(F)
            nc = int(min(8, np.searchsorted(np.cumsum(p_.explained_variance_ratio_), 0.95) + 1, len(F) - 1))
            S = PCA(nc).fit_transform(F)
            obs, k = best_sil(S)
            sd = S.std(0)
            null = np.array([best_sil(rng.standard_normal(S.shape) * sd)[0] for _ in range(a.nsim)])
            rows.append(dict(features=kind, dpi=t, n=len(F), k=k, silhouette=round(obs, 3),
                             null_median=round(float(np.median(null)), 3), null_95pct=round(float(np.percentile(null, 95)), 3),
                             p=round((1 + np.sum(null >= obs)) / (1 + a.nsim), 4)))
    S1 = pd.DataFrame(rows)
    S1.to_csv(gd / "significance_structure.csv", index=False)

    mem = pd.read_csv(gd / "group_membership.csv", index_col=0)
    pref = {"spectra": "spec", "shape (SNV)": "snv", "indices": "idx"}
    rows = []
    for kind, pfx in pref.items():
        cols = [f"{pfx}_{t:g}" for t in times]
        pairs = [(cols[0], c) for c in cols[1:]] + [(c1, c2) for c1, c2 in zip(cols[1:-1], cols[2:])]
        for c1, c2 in pairs:
            d = mem[[c1, c2]].dropna()
            obs = adjusted_rand_score(d[c1], d[c2])
            null = np.array([adjusted_rand_score(d[c1], rng.permutation(d[c2].to_numpy())) for _ in range(2000)])
            rows.append(dict(features=kind, from_dpi=c1.split("_")[1], to_dpi=c2.split("_")[1], n=len(d), ARI=round(obs, 2),
                             null_95pct=round(float(np.percentile(null, 95)), 2), p=round((1 + np.sum(null >= obs)) / 2001, 4),
                             same_group_pct=round(100 * float(np.mean(d[c1].to_numpy() == d[c2].to_numpy())), 0)))
    S2 = pd.DataFrame(rows)
    S2.to_csv(gd / "significance_persistence.csv", index=False)
    pd.set_option("display.width", 200)
    print(S1.to_string(index=False)); print(); print(S2.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spectra"); p.add_argument("indices"); p.add_argument("groups")
    p.add_argument("--exclude", default="ThompsonSeedless"); p.add_argument("--wl-max", type=float, default=750)
    p.add_argument("--nsim", type=int, default=500)
    main(p.parse_args())

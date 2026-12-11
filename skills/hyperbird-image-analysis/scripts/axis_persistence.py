"""Which axes of variation are persistent disk properties? (statistics only)

One PCA per feature set fitted on ALL time points pooled (excluded line left out), so every axis is the same
across time. For each axis:
  var%         share of the variation it carries
  peak         where its loading is largest (bands or indices; description only)
  r 0.5->t     Spearman correlation of the disks' scores at the first time point with their scores at t
               (persistence of the disks' positions), p from 2000 permutations
  bimodal dBIC BIC(1 Gaussian) - BIC(2 Gaussians) of the disks' scores at each time (>6 = strong support for two groups)
Feature sets: shape (SNV) 420-750, shape (SNV) 420-900, indices (z-scored).
Usage: axis_persistence.py SPECTRA.csv INDICES.csv OUTDIR [--exclude ThompsonSeedless] [--n-axes 6]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]


def dbic(x):
    x = x.reshape(-1, 1)
    b1 = GaussianMixture(1, random_state=0).fit(x).bic(x)
    b2 = min(GaussianMixture(2, random_state=s, n_init=3).fit(x).bic(x) for s in range(3))
    return b1 - b2


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    ind = pd.read_csv(a.indices)
    sp = pd.read_csv(a.spectra).merge(ind[["folder", "name", "dpi"]], on=["folder", "name"])
    wcols = [c for c in sp.columns if c.replace(".", "", 1).isdigit()]
    wl = np.array(wcols, float)
    for df in (sp, ind):
        df["disk"] = df["name"].str.split("_", n=1).str[1]
        df["t"] = df["dpi"].str.extract(r"([\d.]+)")[0].astype(float)
    sp = sp[~sp.disk.str.contains(a.exclude)]; ind = ind[~ind.disk.str.contains(a.exclude)]
    times = sorted(sp.t.unique()); t0 = times[0]
    sets = {}
    for hi in (750, 900):
        sel = (wl >= 420) & (wl <= hi); X = sp[wcols].to_numpy(float)[:, sel]; w = wl[sel]
        b = np.digitize(w, np.arange(420, hi + 10, 10)) - 1
        Xb = np.stack([X[:, b == k].mean(1) for k in np.unique(b)], 1); wb = np.array([w[b == k].mean() for k in np.unique(b)])
        Xs = (Xb - Xb.mean(1, keepdims=True)) / Xb.std(1, keepdims=True)
        sets[f"shape 420-{hi}"] = (Xs - Xs.mean(0), sp.disk.to_numpy(), sp.t.to_numpy(), [f"{x:.0f}" for x in wb])
    I = ind[IDX].to_numpy(float)
    sets["indices"] = ((I - I.mean(0)) / I.std(0), ind.disk.to_numpy(), ind.t.to_numpy(), IDX)
    rng = np.random.default_rng(0)
    rows = []
    fig, axs = plt.subplots(len(sets), 2, figsize=(14, 3.6 * len(sets)))
    for r_, (name, (F, disk, t, feat)) in enumerate(sets.items()):
        pca = PCA(a.n_axes).fit(F); S = pca.transform(F)
        for j in range(a.n_axes):
            sc = pd.Series(S[:, j], index=pd.MultiIndex.from_arrays([disk, t]))
            load = pca.components_[j]
            top = np.argsort(-np.abs(load))[:3]
            rec = dict(features=name, axis=f"PC{j + 1}", var_pct=round(100 * pca.explained_variance_ratio_[j], 1),
                       peak=", ".join(f"{feat[k]}({'+' if load[k] > 0 else '-'})" for k in top))
            base = sc.xs(t0, level=1)
            for tt in times[1:]:
                cur = sc.xs(tt, level=1); common = base.index.intersection(cur.index)
                r = spearmanr(base[common], cur[common])[0]
                null = [spearmanr(base[common], rng.permutation(cur[common].to_numpy()))[0] for _ in range(2000)]
                p = (1 + np.sum(np.abs(null) >= abs(r))) / 2001
                rec[f"r 0.5->{tt:g}"] = round(r, 2); rec[f"p 0.5->{tt:g}"] = round(p, 4)
            for tt in times:
                rec[f"dBIC {tt:g}"] = round(dbic(sc.xs(tt, level=1).to_numpy()), 1)
            rows.append(rec)
            if j < 4:
                axs[r_, 0].plot(range(len(feat)), load, lw=1.6, marker="o" if name == "indices" else None, ms=3,
                                label=f"PC{j + 1} ({rec['var_pct']}%)")
                axs[r_, 1].plot(times[1:], [rec[f"r 0.5->{tt:g}"] for tt in times[1:]], marker="o", label=f"PC{j + 1}")
        axs[r_, 0].set_xticks(range(len(feat))[::(1 if name == "indices" else 5)], feat[::(1 if name == "indices" else 5)], fontsize=7)
        axs[r_, 0].axhline(0, color="k", lw=.5); axs[r_, 0].set_title(f"{name}: axis loadings"); axs[r_, 0].legend(fontsize=7)
        axs[r_, 1].axhline(0, color="k", lw=.5); axs[r_, 1].set_ylim(-0.3, 1); axs[r_, 1].set_xlabel("dpi")
        axs[r_, 1].set_ylabel("rank r with 0.5 dpi position"); axs[r_, 1].set_title(f"{name}: do disks keep their position?"); axs[r_, 1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "axis_persistence.png", dpi=125); plt.close(fig)
    R = pd.DataFrame(rows); R.to_csv(out / "axis_persistence.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    cols = ["features", "axis", "var_pct", "peak"] + [c for c in R if c.startswith("r ")] + [c for c in R if c.startswith("p 0.5->") and c.endswith(("1", "2", "3"))]
    print(R[cols].to_string(index=False))
    print(R[["features", "axis"] + [c for c in R if c.startswith("dBIC")]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spectra"); p.add_argument("indices"); p.add_argument("outdir")
    p.add_argument("--exclude", default="ThompsonSeedless"); p.add_argument("--n-axes", type=int, default=6)
    main(p.parse_args())

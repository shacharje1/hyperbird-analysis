"""Unsupervised trends of spectral change, and grouping of disks by their change trajectory.
No labels are used (no REN1, no isolate, no known check); they are only shown afterwards.

1. Change of each disk since the first time point: % of its own first spectrum, 420-750 nm (NIR ripple
   excluded; --wl-max to change), binned to 10 nm. Interior missing time points are filled by linear
   interpolation in time (flagged); disks missing the first or last time point are left out.
2. Trends: PCA of all change spectra (every disk x later time point) -> the main ways spectra change.
3. Trajectory per disk = its scores on the first K trend PCs at every later time point.
4. Clusters: Ward hierarchical clustering of standardised trajectories; k chosen by silhouette (2-6);
   stability = how often pairs co-cluster when 80% of disks are resampled 200 times (consensus).
Usage: trend_clusters.py SPECTRA.csv INDICES.csv REN1.xlsx OUTDIR [--k-pc 3] [--k auto|N] [--check ThompsonSeedless]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

COL = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#eda100", "#e8417f"]


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    ind = pd.read_csv(a.indices)[["folder", "name", "dpi"]]
    sp = pd.read_csv(a.spectra).merge(ind, on=["folder", "name"])
    wcols = [c for c in sp.columns if c.replace(".", "", 1).isdigit()]
    wl = np.array(wcols, float); sel = (wl >= 420) & (wl <= a.wl_max)
    X = sp[wcols].to_numpy(float)[:, sel]; wl = wl[sel]
    edges = np.arange(420, a.wl_max + 10, 10)
    bins = np.digitize(wl, edges) - 1
    Xb = np.stack([X[:, bins == b].mean(1) for b in range(len(edges) - 1) if (bins == b).any()], 1)
    wlb = np.array([wl[bins == b].mean() for b in range(len(edges) - 1) if (bins == b).any()])
    sp["disk"] = sp["name"].str.split("_", n=1).str[1]
    sp["t"] = sp["dpi"].str.extract(r"([\d.]+)")[0].astype(float)
    times = sorted(sp.t.unique()); t0 = times[0]; later = times[1:]
    S = {(d, t): Xb[k] for k, (d, t) in enumerate(zip(sp.disk, sp.t))}
    disks, traj_chg, filled = [], [], []
    for d in sorted(sp.disk.unique()):
        if (d, t0) not in S or (d, later[-1]) not in S:
            continue
        base = S[(d, t0)]
        have = [t for t in later if (d, t) in S]
        C = np.array([(S[(d, t)] - base) / base * 100 for t in have])
        full = np.stack([np.interp(later, have, C[:, j]) for j in range(C.shape[1])], 1)  # (len(later), bands)
        disks.append(d); traj_chg.append(full); filled.append([t for t in later if t not in have])
    disks = np.array(disks); T = np.array(traj_chg)  # (n, T, B)
    n, nt, nb = T.shape
    # 2. trends of change
    pca = PCA(n_components=6).fit(T.reshape(-1, nb))
    scores = pca.transform(T.reshape(-1, nb)).reshape(n, nt, -1)[:, :, :a.k_pc]
    F = scores.reshape(n, -1)
    Fz = (F - F.mean(0)) / F.std(0)
    # 4. clustering
    Z = linkage(Fz, "ward")
    sil = {k: silhouette_score(Fz, fcluster(Z, k, "maxclust")) for k in range(2, 7)}
    k = max(sil, key=sil.get) if a.k == "auto" else int(a.k)
    lab = fcluster(Z, k, "maxclust")
    # order clusters by mean projection on PC1 at the last time point (for consistent colours)
    order = np.argsort([-scores[lab == c, -1, 0].mean() for c in range(1, k + 1)]) + 1
    remap = {c: i + 1 for i, c in enumerate(order)}; lab = np.array([remap[c] for c in lab])
    rng = np.random.default_rng(0); co = np.zeros((n, n)); cnt = np.zeros((n, n))
    for _ in range(200):
        idx = rng.choice(n, int(0.8 * n), replace=False)
        sub = Fz[idx]; l2 = fcluster(linkage(sub, "ward"), k, "maxclust")
        same = l2[:, None] == l2[None, :]
        co[np.ix_(idx, idx)] += same; cnt[np.ix_(idx, idx)] += 1
    cons = co / np.maximum(cnt, 1)
    stab = {c: float(np.mean([cons[i, j] for i in np.where(lab == c)[0] for j in np.where(lab == c)[0] if i != j]))
            if (lab == c).sum() > 1 else np.nan for c in range(1, k + 1)}
    member_stab = np.array([cons[i, lab == lab[i]].sum() - 1 for i in range(n)]) / np.maximum((lab[:, None] == lab).sum(1) - 1, 1)

    ren = pd.read_excel(a.ren1); ren["vine"] = ren["Sample"].str.replace("sKarad_", "", regex=False)
    rs = dict(zip(ren.vine, ren.Ren1))
    vine = [d.rsplit("_", 1)[0].replace("sKarad_", "") for d in disks]
    iso = [d.rsplit("_", 1)[1] for d in disks]
    tab = pd.DataFrame(dict(disk=disks, vine=vine, isolate=iso, cluster=lab, stability=member_stab.round(2),
                            filled_dpi=[",".join(f"{t:g}" for t in f) for f in filled],
                            ren1_marker=[rs.get(v) for v in vine]))
    for j in range(a.k_pc):
        tab[f"PC{j + 1}_at_{later[-1]:g}dpi"] = scores[:, -1, j].round(2)
    tab = tab.sort_values(["cluster", f"PC1_at_{later[-1]:g}dpi"], ascending=[True, False])
    tab.to_csv(out / "trend_clusters.csv", index=False)

    # figure 1: what the trends are
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for j in range(a.k_pc):
        axs[0].plot(wlb, pca.components_[j], lw=2, color=COL[j], label=f"trend PC{j + 1} ({pca.explained_variance_ratio_[j] * 100:.0f}%)")
    axs[0].axhline(0, color="k", lw=.5); axs[0].set_xlabel("nm"); axs[0].set_ylabel("loading (change spectrum)")
    axs[0].legend(fontsize=8); axs[0].set_title("Main ways the disk spectra change since 0.5 dpi")
    m = T.mean(0)
    for i, t in enumerate(later):
        axs[1].plot(wlb, m[i], color=plt.get_cmap("viridis")(i / (nt - 1)), lw=1.6, label=f"{t:g} dpi")
    axs[1].axhline(0, color="k", lw=.5); axs[1].set_xlabel("nm"); axs[1].set_ylabel("% change since 0.5 dpi")
    axs[1].set_title(f"Mean change of all {n} disks (common drift)"); axs[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "trends_pca.png", dpi=130); plt.close(fig)

    # figure 2: clusters - trajectories on trend PCs, and mean change spectra at last time point
    fig, axs = plt.subplots(2, max(a.k_pc, 2), figsize=(4.6 * max(a.k_pc, 2), 8))
    for j in range(a.k_pc):
        ax = axs[0, j]
        for i in range(n):
            ax.plot(later, scores[i, :, j], color=COL[lab[i] - 1], alpha=.25, lw=.8)
        for c in range(1, k + 1):
            ax.plot(later, scores[lab == c, :, j].mean(0), color=COL[c - 1], lw=2.5, marker="o", label=f"group {c} (n={int((lab == c).sum())})")
        if a.check:
            for i in np.where([v == a.check for v in vine])[0]:
                ax.plot(later, scores[i, :, j], color="k", lw=1.5, ls="--", label=f"{a.check} {iso[i]}")
        ax.axhline(0, color="grey", lw=.5); ax.set_xlabel("dpi"); ax.set_title(f"trend PC{j + 1} score over time")
    axs[0, 0].legend(fontsize=7)
    for c in range(1, k + 1):
        mm = T[lab == c, -1].mean(0); sd = T[lab == c, -1].std(0)
        axs[1, 0].plot(wlb, mm, color=COL[c - 1], lw=2, label=f"group {c}"); axs[1, 0].fill_between(wlb, mm - sd, mm + sd, color=COL[c - 1], alpha=.15)
    axs[1, 0].axhline(0, color="k", lw=.5); axs[1, 0].set_xlabel("nm"); axs[1, 0].set_ylabel(f"% change at {later[-1]:g} dpi")
    axs[1, 0].set_title("Mean change spectrum per group (±SD)"); axs[1, 0].legend(fontsize=7)
    ks = list(sil); axs[1, 1].bar(ks, [sil[x] for x in ks], color=["C1" if x == k else "0.6" for x in ks])
    axs[1, 1].set_xlabel("number of groups"); axs[1, 1].set_ylabel("silhouette"); axs[1, 1].set_title(f"choice of k (k={k}); stability " +
                                                                                                       ", ".join(f"g{c}={stab[c]:.2f}" for c in stab))
    if a.k_pc > 2:
        dendrogram(Z, ax=axs[1, 2], labels=[f"{v}_{s}" for v, s in zip(vine, iso)], leaf_font_size=5, color_threshold=Z[-(k - 1), 2])
        axs[1, 2].set_title("Ward dendrogram")
    fig.tight_layout(); fig.savefig(out / "trend_clusters.png", dpi=130); plt.close(fig)

    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
    print("explained variance of trend PCs:", (pca.explained_variance_ratio_[:6] * 100).round(1))
    print("silhouette:", {x: round(v, 3) for x, v in sil.items()}, "-> k =", k, " stability:", {c: round(v, 2) for c, v in stab.items()})
    print(tab.to_string(index=False))
    np.savez(out / "trend_data.npz", T=T, wl=wlb, later=later, disks=disks, lab=lab, scores=scores, comps=pca.components_)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spectra"); p.add_argument("indices"); p.add_argument("ren1"); p.add_argument("outdir")
    p.add_argument("--k-pc", type=int, default=3); p.add_argument("--k", default="auto")
    p.add_argument("--wl-max", type=float, default=750); p.add_argument("--check", default="ThompsonSeedless")
    main(p.parse_args())

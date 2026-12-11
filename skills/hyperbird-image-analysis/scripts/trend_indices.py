"""Unsupervised trends of index change and grouping of disks by index trajectories (no labels used).
Same process as trend_clusters.py, with the vegetation/colour indices instead of the spectrum.

1. Change of each index since the first time point (index(t) - index(t0)) per disk; interior gaps filled by
   linear interpolation in time; disks missing the first or last time point left out.
2. Each index's changes are divided by their pooled SD over all disks and time points (scaling only).
3. Trends: PCA of the standardised change vectors -> which indices move together.
4. Groups: Ward clustering of the trajectories on the first K trend PCs; k by silhouette; stability by
   resampling 80% of disks 200 times.
5. Timing: early (t0->split) and late (split->last) rate of trend PC1, with the known check marked; and
   check-likeness = projection of each disk's standardised change onto the check's mean change at the last time.
Usage: trend_indices.py INDICES.csv OUTDIR [--k-pc 3] [--k auto|N] [--check ThompsonSeedless] [--split 3]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#eda100", "#e8417f"]


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.indices)
    d["disk"] = d["name"].str.split("_", n=1).str[1]
    d["t"] = d["dpi"].str.extract(r"([\d.]+)")[0].astype(float)
    times = sorted(d.t.unique()); t0 = times[0]; later = times[1:]
    V = {(r.disk, r.t): r[IDX].to_numpy(float) for _, r in d.iterrows()}
    disks, traj, filled = [], [], []
    for k in sorted(d.disk.unique()):
        if (k, t0) not in V or (k, later[-1]) not in V:
            continue
        have = [t for t in later if (k, t) in V]
        C = np.array([V[(k, t)] - V[(k, t0)] for t in have])
        traj.append(np.stack([np.interp(later, have, C[:, j]) for j in range(len(IDX))], 1))
        disks.append(k); filled.append([t for t in later if t not in have])
    disks = np.array(disks); T = np.array(traj)  # (n, T, I)
    n, nt, ni = T.shape
    sd = T.reshape(-1, ni).std(0)
    Tz = T / sd
    pca = PCA(n_components=min(6, ni)).fit(Tz.reshape(-1, ni))
    comps = pca.components_.copy()
    lab_short = [x.replace("sKarad_", "").replace(a.check, "TS") for x in disks]
    ts = [i for i, x in enumerate(lab_short) if x.startswith("TS")]
    sc = pca.transform(Tz.reshape(-1, ni)).reshape(n, nt, -1)
    # orient each trend so the check's mean score at the last time is positive (sign only, for readability)
    for j in range(comps.shape[0]):
        if ts and sc[ts, -1, j].mean() < 0:
            sc[:, :, j] *= -1; comps[j] *= -1
    scores = sc[:, :, :a.k_pc]
    Fz = scores.reshape(n, -1); Fz = (Fz - Fz.mean(0)) / Fz.std(0)
    Z = linkage(Fz, "ward")
    sil = {k: silhouette_score(Fz, fcluster(Z, k, "maxclust")) for k in range(2, 7)}
    k = max(sil, key=sil.get) if a.k == "auto" else int(a.k)
    lab = fcluster(Z, k, "maxclust")
    order = np.argsort([-scores[lab == c, -1, 0].mean() for c in range(1, k + 1)]) + 1
    remap = {c: i + 1 for i, c in enumerate(order)}; lab = np.array([remap[c] for c in lab])
    rng = np.random.default_rng(0); co = np.zeros((n, n)); cnt = np.zeros((n, n))
    for _ in range(200):
        idx = rng.choice(n, int(0.8 * n), replace=False)
        l2 = fcluster(linkage(Fz[idx], "ward"), k, "maxclust")
        co[np.ix_(idx, idx)] += l2[:, None] == l2[None, :]; cnt[np.ix_(idx, idx)] += 1
    cons = co / np.maximum(cnt, 1)
    stab = np.array([(cons[i, lab == lab[i]].sum() - 1) / max((lab == lab[i]).sum() - 1, 1) for i in range(n)])
    # timing on trend PC1
    tt = np.r_[t0, later]; P = np.c_[np.zeros(n), scores[:, :, 0]]; m = np.searchsorted(tt, a.split)
    early = (P[:, m] - P[:, 0]) / (tt[m] - tt[0]); late = (P[:, -1] - P[:, m]) / (tt[-1] - tt[m])
    # check-likeness in index space
    sig = Tz[ts, -1].mean(0) if ts else np.full(ni, np.nan)
    like = Tz[:, -1] @ sig / (sig @ sig)
    tab = pd.DataFrame(dict(disk=lab_short, group=lab, stability=stab.round(2), early_rate=early.round(2), late_rate=late.round(2),
                            check_likeness_last=like.round(2), filled_dpi=[";".join(f"{t:g}" for t in f) for f in filled]))
    for j, ix in enumerate(IDX):
        tab[f"d_{ix}_last"] = T[:, -1, j].round(4)
    tab = tab.sort_values("late_rate", ascending=False)
    tab.to_csv(out / "index_trends.csv", index=False)
    pd.DataFrame(comps[:a.k_pc], columns=IDX, index=[f"PC{j + 1}" for j in range(a.k_pc)]).round(3).to_csv(out / "index_trend_loadings.csv")

    # figure 1: trend loadings + check's standardised change
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(ni); w = 0.8 / a.k_pc
    for j in range(a.k_pc):
        axs[0].bar(x + (j - (a.k_pc - 1) / 2) * w, comps[j], w, color=COL[j], label=f"trend PC{j + 1} ({pca.explained_variance_ratio_[j] * 100:.0f}%)")
    axs[0].set_xticks(x, IDX); axs[0].axhline(0, color="k", lw=.5); axs[0].legend(fontsize=8)
    axs[0].set_title("Which indices change together (loadings; sign set so TS at 10 dpi is +)")
    for i in ts:
        axs[1].plot(x, Tz[i, -1], marker="D", color="k", lw=1.2, label=f"{lab_short[i]} at {later[-1]:g} dpi")
    lo, hi = np.percentile(Tz[:, -1], [10, 90], 0)
    axs[1].fill_between(x, lo, hi, color="0.7", alpha=.4, label=f"all disks at {later[-1]:g} dpi (10-90%)")
    axs[1].set_xticks(x, IDX); axs[1].axhline(0, color="k", lw=.5); axs[1].legend(fontsize=8)
    axs[1].set_ylabel("change since 0.5 dpi (pooled SD units)"); axs[1].set_title("Known susceptible check vs the panel")
    fig.tight_layout(); fig.savefig(out / "index_trends.png", dpi=130); plt.close(fig)

    # figure 2: trajectories by group, silhouette, dendrogram
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    for j in range(min(3, a.k_pc)):
        ax = axs[0, j]
        for i in range(n):
            ax.plot(later, scores[i, :, j], color=COL[lab[i] - 1], alpha=.25, lw=.8)
        for c in range(1, k + 1):
            ax.plot(later, scores[lab == c, :, j].mean(0), color=COL[c - 1], lw=2.5, marker="o", label=f"group {c} (n={int((lab == c).sum())})")
        for i in ts:
            ax.plot(later, scores[i, :, j], color="k", ls="--", lw=1.5, label=lab_short[i])
        ax.axhline(0, color="grey", lw=.5); ax.set_xlabel("dpi"); ax.set_title(f"index trend PC{j + 1} over time")
    axs[0, 0].legend(fontsize=7)
    ks = list(sil); axs[1, 0].bar(ks, [sil[v] for v in ks], color=["C1" if v == k else "0.6" for v in ks])
    axs[1, 0].set_xlabel("number of groups"); axs[1, 0].set_ylabel("silhouette")
    axs[1, 0].set_title(f"k={k}; stability " + ", ".join(f"g{c}={stab[lab == c].mean():.2f}" for c in range(1, k + 1)))
    ax = axs[1, 1]; ax.axhline(0, color="0.7", lw=.6); ax.axvline(0, color="0.7", lw=.6)
    for i in range(n):
        c = "k" if i in ts else ("#eb6834" if lab_short[i].endswith("258") else "#2a78d6")
        ax.scatter(early[i], late[i], s=55 if i in ts else 22, color=c, marker="D" if i in ts else "o", zorder=3)
        ax.annotate(lab_short[i], (early[i], late[i]), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
    E = np.c_[early, late]; s2 = E.std(0); cm_ = E[ts].mean(0) if ts else E.mean(0)
    for r in (1, 2):
        ax.add_patch(Ellipse(cm_, 2 * r * s2[0], 2 * r * s2[1], fill=False, ls="--", color="k", alpha=.5))
    ax.set_xlabel(f"early rate {t0:g}→{tt[m]:g} dpi (trend PC1/day)"); ax.set_ylabel(f"late rate {tt[m]:g}→{later[-1]:g} dpi")
    ax.set_title("Timing of the main index trend (◆ = TS; blue G19, orange 258)", fontsize=9)
    dendrogram(Z, ax=axs[1, 2], labels=lab_short, leaf_font_size=5, color_threshold=Z[-(k - 1), 2]); axs[1, 2].set_title("Ward dendrogram")
    fig.tight_layout(); fig.savefig(out / "index_trend_clusters.png", dpi=130); plt.close(fig)

    pd.set_option("display.width", 230)
    print("explained:", (pca.explained_variance_ratio_ * 100).round(1), " silhouette:", {v: round(s, 3) for v, s in sil.items()}, "k =", k)
    print(pd.DataFrame(comps[:a.k_pc], columns=IDX, index=[f"PC{j + 1}" for j in range(a.k_pc)]).round(2).to_string())
    for c in range(1, k + 1):
        print(f"group {c} (n={(lab == c).sum()}, stab {stab[lab == c].mean():.2f}):", ", ".join(np.array(lab_short)[lab == c]))
    print(tab[["disk", "group", "early_rate", "late_rate", "check_likeness_last", "d_PSRI_last", "d_NDVI_last", "d_L*_last", "d_b*_last"]].head(14).to_string(index=False))
    np.savez(out / "index_trend_data.npz", T=T, disks=disks, lab=lab, scores=scores, comps=comps, later=later)

    from fold_note import flag_note
    flag_note(d, out=out, what="trend_indices")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices"); p.add_argument("outdir")
    p.add_argument("--k-pc", type=int, default=3); p.add_argument("--k", default="auto")
    p.add_argument("--check", default="ThompsonSeedless"); p.add_argument("--split", type=float, default=3)
    main(p.parse_args())

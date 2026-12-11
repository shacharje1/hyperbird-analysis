"""Unsupervised grouping of disks by spectral signature and by indices, per time point and by change.
Uses no labels: the excluded line (default ThompsonSeedless) is left out of every fit and only placed into
the finished groups at the end (nearest group centre, with its distance relative to the group's own spread).

Feature sets
  spec_<t>    reflectance 420-<wl-max> nm, 10 nm bins, at time t (brightness + shape)
  snv_<t>     same after SNV (shape only) - reported as agreement with spec_<t>
  idx_<t>     10 indices at time t, each z-scored over the disks
  spec_change change spectra since t0 at every later time, stacked (trajectory; % of own t0)
  idx_change  index changes since t0 at every later time, stacked (each index scaled by its pooled SD)
For each set: PCA (components to 95% variance, max 8) -> Ward clustering; k = best silhouette in 2..6;
stability = mean co-clustering of members over 200 resamples of 80% of disks.
Checks: (1) leaf pairing - fraction of vines whose two disks share a group vs the permutation expectation;
(2) isolate - cross-table group x isolate (scan blocks: G19 first, 258 second); (3) consistency over time -
adjusted Rand index between the per-time partitions.
Usage: group_disks.py SPECTRA.csv INDICES.csv OUTDIR [--exclude ThompsonSeedless] [--wl-max 750]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#eda100", "#e8417f"]


def cluster(F, kmax=6, nres=200, seed=0):
    """F: (n, p) standardised features -> labels, k, silhouette dict, per-member stability, pca, scores."""
    pca = PCA().fit(F)
    nc = int(min(8, np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95) + 1, F.shape[0] - 1))
    Z = PCA(nc).fit(F); S = Z.transform(F)
    L = linkage(S, "ward")
    sil = {k: silhouette_score(S, fcluster(L, k, "maxclust")) for k in range(2, min(kmax, len(F) - 1) + 1)}
    k = max(sil, key=sil.get); lab = fcluster(L, k, "maxclust")
    rng = np.random.default_rng(seed); n = len(F); co = np.zeros((n, n)); cnt = np.zeros((n, n))
    for _ in range(nres):
        ix = rng.choice(n, int(0.8 * n), replace=False)
        l2 = fcluster(linkage(S[ix], "ward"), k, "maxclust")
        co[np.ix_(ix, ix)] += l2[:, None] == l2[None, :]; cnt[np.ix_(ix, ix)] += 1
    cons = co / np.maximum(cnt, 1)
    stab = np.array([(cons[i, lab == lab[i]].sum() - 1) / max((lab == lab[i]).sum() - 1, 1) for i in range(n)])
    return lab, k, sil, stab, Z, S, nc


def pair_check(lab, vines, nperm=2000, seed=0):
    """Fraction of vines (with both disks present) whose two disks share a group, and the permutation p."""
    v = pd.Series(lab, index=vines)
    both = [x for x in set(vines) if (np.array(vines) == x).sum() == 2]
    if not both:
        return np.nan, np.nan, 0
    obs = np.mean([v[x].nunique() == 1 for x in both])
    rng = np.random.default_rng(seed); null = []
    for _ in range(nperm):
        p = pd.Series(rng.permutation(lab), index=vines)
        null.append(np.mean([p[x].nunique() == 1 for x in both]))
    return obs, float(np.mean(null)), (1 + np.sum(np.array(null) >= obs)) / (1 + nperm), len(both)


def align(ref, lab):
    """Relabel lab to best match ref (Hungarian on overlap) so colours are comparable across time."""
    if ref is None:
        return lab
    ur, ul = np.unique(ref), np.unique(lab)
    M = np.array([[np.sum((ref == r) & (lab == l)) for l in ul] for r in ur])
    ri, ci = linear_sum_assignment(-M)
    mp = {ul[c]: ur[r] for r, c in zip(ri, ci)}
    nxt = max(ur.max(), ul.max()) + 1
    for l in ul:
        if l not in mp:
            mp[l] = nxt; nxt += 1
    return np.array([mp[l] for l in lab])


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    ind = pd.read_csv(a.indices)
    sp = pd.read_csv(a.spectra).merge(ind[["folder", "name", "dpi"]], on=["folder", "name"])
    wcols = [c for c in sp.columns if c.replace(".", "", 1).isdigit()]
    wl = np.array(wcols, float); sel = (wl >= 420) & (wl <= a.wl_max)
    X = sp[wcols].to_numpy(float)[:, sel]; w = wl[sel]
    b = np.digitize(w, np.arange(420, a.wl_max + 10, 10)) - 1
    Xb = np.stack([X[:, b == k].mean(1) for k in np.unique(b)], 1); wlb = np.array([w[b == k].mean() for k in np.unique(b)])
    for df in (sp, ind):
        df["disk"] = df["name"].str.split("_", n=1).str[1].str.replace("sKarad_", "", regex=False)
        df["t"] = df["dpi"].str.extract(r"([\d.]+)")[0].astype(float)
    times = sorted(sp.t.unique()); t0 = times[0]; later = times[1:]
    SPEC = {(d, t): Xb[k] for k, (d, t) in enumerate(zip(sp.disk, sp.t))}
    IND = {(r.disk, r.t): r[IDX].to_numpy(float) for _, r in ind.iterrows()}
    all_disks = sorted(set(sp.disk))
    excl = [d for d in all_disks if a.exclude in d]
    disks = [d for d in all_disks if d not in excl]
    vine_of = lambda d: d.rsplit("_", 1)[0]
    iso_of = lambda d: d.rsplit("_", 1)[1]

    sets = {}
    for t in times:
        ds = [d for d in disks if (d, t) in SPEC]
        R = np.array([SPEC[(d, t)] for d in ds])
        sets[f"spec_{t:g}"] = (ds, R - R.mean(0), "spec", t, (R.mean(0), None))
        Rs = (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True)
        sets[f"snv_{t:g}"] = (ds, Rs - Rs.mean(0), "snv", t, (Rs.mean(0), None))
        I = np.array([IND[(d, t)] for d in ds]); mu, sd = I.mean(0), I.std(0)
        sets[f"idx_{t:g}"] = (ds, (I - mu) / sd, "idx", t, (mu, sd))

    def trajectories(V, scale):
        ds, rows = [], []
        for d in disks:
            if (d, t0) not in V or (d, later[-1]) not in V:
                continue
            have = [t for t in later if (d, t) in V]
            C = np.array([(V[(d, t)] - V[(d, t0)]) / (V[(d, t0)] if scale == "pct" else 1) * (100 if scale == "pct" else 1) for t in have])
            rows.append(np.stack([np.interp(later, have, C[:, j]) for j in range(C.shape[1])], 1)); ds.append(d)
        return ds, np.array(rows)
    dsS, TS_ = trajectories(SPEC, "pct"); F = TS_.reshape(len(dsS), -1)
    sets["spec_change"] = (dsS, F - F.mean(0), "spec_change", None, (F.mean(0), None))
    dsI, TI = trajectories(IND, "abs"); sdI = TI.reshape(-1, len(IDX)).std(0); F = (TI / sdI).reshape(len(dsI), -1)
    sets["idx_change"] = (dsI, F - F.mean(0), "idx_change", None, (F.mean(0), sdI))

    results, labels = [], {}
    for name, (ds, F, kind, t, _) in sets.items():
        lab, k, sil, stab, Z, S, nc = cluster(F)
        labels[name] = pd.Series(lab, index=ds)
        pc = pair_check(lab, [vine_of(d) for d in ds])
        ct = pd.crosstab(lab, [iso_of(d) for d in ds])
        iso_purity = float(ct.max(axis=1).sum() / ct.values.sum())
        results.append(dict(set=name, kind=kind, dpi=t, n=len(ds), n_pc=nc, k=k, silhouette=round(sil[k], 3),
                            sil_next=round(sorted(sil.values())[-2], 3), stability=round(stab.mean(), 2),
                            min_group_stab=round(min(stab[lab == c].mean() for c in np.unique(lab)), 2),
                            sizes="/".join(str((lab == c).sum()) for c in np.unique(lab)),
                            leaf_pairs_together=round(pc[0], 2), leaf_pairs_expected=round(pc[1], 2), leaf_pair_p=round(pc[2], 4), n_pairs=pc[3],
                            isolate_purity=round(iso_purity, 2), _Z=Z, _S=S, _lab=lab, _ds=ds, _stab=stab))
    # align labels over time for display, and ARI between consecutive time points
    for kind in ("spec", "snv", "idx"):
        ref = None
        for t in times:
            n_ = f"{kind}_{t:g}"; s = labels[n_]
            if ref is not None:
                common = s.index.intersection(ref.index)
                lab_al = align(ref[common].to_numpy(), s[common].to_numpy())
                mp = dict(zip(s[common].to_numpy(), lab_al))
                labels[n_] = s.map(lambda x: mp.get(x, x + 10))
            ref = labels[n_]
    ari = {}
    for kind in ("spec", "snv", "idx"):
        for t1, t2 in zip(times[:-1], times[1:]):
            s1, s2 = labels[f"{kind}_{t1:g}"], labels[f"{kind}_{t2:g}"]; c = s1.index.intersection(s2.index)
            ari[f"{kind} {t1:g}->{t2:g}"] = round(adjusted_rand_score(s1[c], s2[c]), 2)
    for t in times:
        s1, s2 = labels[f"spec_{t:g}"], labels[f"snv_{t:g}"]; c = s1.index.intersection(s2.index)
        ari[f"spec vs snv {t:g}"] = round(adjusted_rand_score(s1[c], s2[c]), 2)
        s1, s2 = labels[f"spec_{t:g}"], labels[f"idx_{t:g}"]; c = s1.index.intersection(s2.index)
        ari[f"spec vs idx {t:g}"] = round(adjusted_rand_score(s1[c], s2[c]), 2)
    c = labels["spec_change"].index.intersection(labels["idx_change"].index)
    ari["spec_change vs idx_change"] = round(adjusted_rand_score(labels["spec_change"][c], labels["idx_change"][c]), 2)

    # place the excluded line into each finished grouping
    for r in results:
        name = r["set"]; ds, F, kind, t, (mu, sd) = sets[name]
        Z, S = r["_Z"], r["_S"]; lab = labels[name].reindex(ds).to_numpy()
        cent = {c: S[lab == c].mean(0) for c in np.unique(lab)}
        spread = {c: np.sqrt(((S[lab == c] - cent[c]) ** 2).sum(1)).mean() for c in cent}
        for d in excl:
            v = None
            if kind in ("spec", "snv", "idx") and (d, t) in SPEC:
                if kind == "spec":
                    v = SPEC[(d, t)] - mu
                elif kind == "snv":
                    x = SPEC[(d, t)]; v = (x - x.mean()) / x.std() - mu
                else:
                    v = (IND[(d, t)] - mu) / sd
            elif kind in ("spec_change", "idx_change"):
                V = SPEC if kind == "spec_change" else IND
                if (d, t0) in V and (d, later[-1]) in V:
                    have = [tt for tt in later if (d, tt) in V]
                    if kind == "spec_change":
                        C = np.array([(V[(d, tt)] - V[(d, t0)]) / V[(d, t0)] * 100 for tt in have])
                    else:
                        C = np.array([V[(d, tt)] - V[(d, t0)] for tt in have])
                    C = np.stack([np.interp(later, have, C[:, j]) for j in range(C.shape[1])], 1)
                    v = (C if kind == "spec_change" else C / sd).ravel() - mu
            if v is None:
                r[f"place_{d}"] = "n/a"; continue
            s = Z.transform(v[None])[0]
            dist = {c: np.sqrt(((s - cent[c]) ** 2).sum()) / spread[c] for c in cent}
            c = min(dist, key=dist.get)
            r[f"place_{d}"] = f"g{c} ({dist[c]:.1f}x spread)"
            r.setdefault("_place", {})[d] = (c, dist[c])


    # leaf similarity over time: median distance between the two disks of a leaf / median distance between disks of different leaves
    rows_leaf = []
    for kind in ("spec", "snv", "idx"):
        for t in times:
            ds, F, *_ = sets[f"{kind}_{t:g}"]
            v = np.array([vine_of(d) for d in ds]); Dm = np.sqrt(((F[:, None] - F[None]) ** 2).sum(-1))
            same = [Dm[i, j] for i in range(len(ds)) for j in range(i + 1, len(ds)) if v[i] == v[j]]
            diff = [Dm[i, j] for i in range(len(ds)) for j in range(i + 1, len(ds)) if v[i] != v[j]]
            rng = np.random.default_rng(1); null = []
            for _ in range(1000):
                pv = rng.permutation(v)
                null.append(np.median([Dm[i, j] for i in range(len(ds)) for j in range(i + 1, len(ds)) if pv[i] == pv[j]]))
            ratio = np.median(same) / np.median(diff)
            rows_leaf.append(dict(kind=kind, dpi=t, n_pairs=len(same), within_leaf_over_between=round(ratio, 3),
                                  p_leaf_more_similar=round((1 + np.sum(np.array(null) <= np.median(same))) / 1001, 4)))
    leafdf = pd.DataFrame(rows_leaf); leafdf.to_csv(out / "leaf_similarity_over_time.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for kind, c in (("spec", "#2a78d6"), ("snv", "#1baf7a"), ("idx", "#eb6834")):
        g = leafdf[leafdf.kind == kind]; ax.plot(g.dpi, g.within_leaf_over_between, marker="o", color=c, label={"spec": "spectra", "snv": "spectral shape (SNV)", "idx": "indices"}[kind])
        for _, r_ in g.iterrows():
            if r_.p_leaf_more_similar < 0.05:
                ax.scatter(r_.dpi, r_.within_leaf_over_between, s=90, facecolor="none", edgecolor=c)
    ax.axhline(1, color="k", lw=.6, ls=":"); ax.set_xlabel("dpi"); ax.set_ylabel("distance within leaf / between leaves")
    ax.set_title("Do the two disks of a leaf look alike? (<1 = yes; ring = p<0.05)", fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "leaf_similarity_over_time.png", dpi=130); plt.close(fig)
    tab = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    tab.to_csv(out / "grouping_summary.csv", index=False)
    pd.Series(ari).to_csv(out / "grouping_agreement_ari.csv", header=["ARI"])
    mem = pd.DataFrame(labels).reindex(disks); mem.to_csv(out / "group_membership.csv")

    # figure 1: membership matrix (rows = disks, columns = feature sets), sorted by spec_change then vine
    cols = [f"spec_{t:g}" for t in times] + ["spec_change"] + [f"idx_{t:g}" for t in times] + ["idx_change"]
    M = mem[cols]
    order = M.sort_values(["spec_change", "idx_change"] + [f"spec_{t:g}" for t in times]).index
    M = M.loc[order]
    cmap = ListedColormap(COL + ["#999999"] * 10)
    fig, ax = plt.subplots(figsize=(11, 0.23 * len(M) + 2))
    ax.imshow(M.to_numpy(float) - 1, aspect="auto", cmap=cmap, vmin=0, vmax=len(COL) + 9, interpolation="nearest")
    ax.set_xticks(range(len(cols)), [c.replace("spec_", "spectra ").replace("idx_", "indices ").replace("change", "change 0.5→10") for c in cols],
                  rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(M)), M.index, fontsize=6.5)
    for j in (len(times), len(times) + 1 + len(times)):
        ax.axvline(j - .5, color="k", lw=1.2)
    ax.axvline(len(times) + .5, color="k", lw=1.2)
    for i, d in enumerate(M.index):
        for j, cname in enumerate(cols):
            v = M.iat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=5.5, color="w")
    stab_txt = "  ".join(f"{r['set'].replace('spec_', 's').replace('idx_', 'i')}:k={r['k']},stab={r['stability']}" for r in results if not r["set"].startswith("snv"))
    ax.set_title(f"Groups found without labels ({a.exclude} excluded); colours aligned across time points\n" + stab_txt, fontsize=7)
    fig.tight_layout(); fig.savefig(out / "group_membership.png", dpi=140); plt.close(fig)

    # figure 2: what distinguishes the groups (group mean spectra / indices) for each set
    fig, axs = plt.subplots(3, len(times) + 1, figsize=(3.3 * (len(times) + 1), 9.5))
    for j, t in enumerate(times + ["change"]):
        for i, kind in enumerate(("spec", "idx", "snv")):
            ax = axs[i, j]
            name = f"{kind}_{t:g}" if t != "change" else ("spec_change" if kind == "spec" else "idx_change" if kind == "idx" else None)
            if name is None:
                ax.set_axis_off(); continue
            ds, F, _, _, (mu, sd) = sets[name]; lab = labels[name].reindex(ds).to_numpy()
            for c in np.unique(lab):
                m = F[lab == c].mean(0) + (mu if kind != "idx" else 0)
                if name == "spec_change":
                    m = m.reshape(len(later), -1)[-1]; xs = wlb
                elif name == "idx_change":
                    m = m.reshape(len(later), -1)[-1]; xs = np.arange(len(IDX))
                else:
                    xs = wlb if kind != "idx" else np.arange(len(IDX))
                ax.plot(xs, m, color=(COL + ["#999999"] * 10)[int(c) - 1], lw=1.6, marker="o" if kind.startswith("idx") else None, ms=3,
                        label=f"g{int(c)} n={(lab == c).sum()}")
            if kind.startswith("idx"):
                ax.set_xticks(range(len(IDX)), IDX, rotation=90, fontsize=6)
            ax.set_title({"spec": "spectra", "idx": "indices (z)", "snv": "spectra SNV"}[kind] + (f" {t:g} dpi" if t != "change" else " change at 10 dpi"), fontsize=8)
            ax.tick_params(labelsize=6); ax.legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(out / "group_profiles.png", dpi=120); plt.close(fig)

    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print(tab.drop(columns=["kind"]).to_string(index=False))
    print("\nagreement (adjusted Rand index; 1 = identical partitions, 0 = chance):")
    print(pd.Series(ari).to_string())
    print(leafdf.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spectra"); p.add_argument("indices"); p.add_argument("outdir")
    p.add_argument("--exclude", default="ThompsonSeedless"); p.add_argument("--wl-max", type=float, default=750)
    main(p.parse_args())

"""Leaf-anatomy traits per disk at 0 dpi (veins, lamina, curl) and whether they relate to defense vs disease, Exp4 and Exp5.

Source: the batch run's per-disk NDVI map (batch_v1/masks/*.npz, 4x4 binned, ~545 px across a disk). Veins have lower NDVI
than the lamina, so they show as dark ridges. Area used = disk core minus off-angle (curled/folded) pixels, eroded 8 px.
Vein traits (thresholds fixed once on the pooled 0 dpi disks of both experiments, so every disk is measured the same way):
  vein_frac        fraction of area on veins (Sato ridge filter, sigma 1-2 px, response > pooled 80th percentile)
  vein_len         vein skeleton length per 1000 px of area (vein density)
  areole_n         number of enclosed lamina patches (areoles) per 10,000 px; areole_area = their median size (px)
  major_frac       fraction of area on major veins (sigma 4-6 px ridges, > pooled 95th pct, long components only)
  major_len        major-vein skeleton length per 1000 px; major_width = mean width of major veins (px, 2 x distance to edge)
  vein_contrast    lamina NDVI minus NDVI on the vein skeleton (how distinct veins are)
  ndvi_tex         median local SD (5 px) of NDVI in the lamina (texture)
Other leaf traits at 0 dpi from the pipeline (pixel/indices.csv, spectra): NDVI, CIgreen, ARI, PRI, NIR 760-880, red-edge
  position proxy R750/R705, frac_offangle (curl), tissue_px (flat disk area), lesion_frac (pale area).
Tests, resistant vines (Chardonnay separately), class by BlackBird at 10 dpi (diseased >= 50 %, defended < 25 %), for the
hyphae and the spore split:
  disk  : OLS trait ~ class + vine + isolate, SE clustered by leaf (does the trait differ, given vine and isolate?)
  leaf  : same-leaf pairs, diseased minus defended disks of one leaf, t test over leaves
  cont. : Spearman of trait with hyphae/spores at 10 dpi after removing vine and isolate means (residuals)
  between leaves: leaf-mean trait vs leaf-mean disease, after removing vine means
BH-FDR over traits within each experiment x split x test.
Usage: exp45_leaf_veins.py OUT
"""
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats
from skimage.filters import sato
from skimage.morphology import skeletonize
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
SA = Path("/path/to/analysis")
EXP = {"Exp4": (SA / "Exp4_analysis/exp4_pipeline/results", SA / "Exp4_analysis/batch_v1/masks"),
       "Exp5": (SA / "Exp5_analysis/exp5_pipeline/results", SA / "Exp5_analysis/batch_v1/masks")}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def bits(z, k, sh):
    return np.unpackbits(z[k])[:sh[0] * sh[1]].reshape(sh).astype(bool)


def maps(f):
    z = np.load(f); sh = tuple(z["shape_bin"])
    core = bits(z, "core", sh) & ~bits(z, "offangle", sh)
    valid = ndimage.binary_erosion(core, iterations=8)
    nd = z["ndvi_bin"].astype(np.float32)
    fill = np.nanmedian(nd[valid]) if valid.sum() else 0.6
    ndf = np.where(core & np.isfinite(nd), nd, fill)
    small = sato(ndf, sigmas=[1, 2], black_ridges=True)
    big = sato(ndf, sigmas=[4, 6], black_ridges=True)
    return nd, valid, small, big


# ---------- pass 1: responses, pooled thresholds
REC = []
for e, (res, mdir) in EXP.items():
    ix = pd.read_csv(res / "pixel/indices.csv", dtype={"cond": str})
    ix = ix[ix.dpi == "0 dpi"].drop_duplicates("id")
    for _, r in ix.iterrows():
        f = mdir / f"{r.folder.replace('/', '__')}__{r['name']}.npz"
        if f.exists():
            REC.append((e, int(r.id), f))
print("disks", len(REC))
samp_s, samp_b = [], []
rng = np.random.default_rng(0)
for e, i, f in REC[::3]:
    nd, valid, s, b = maps(f)
    if valid.sum() < 1000: continue
    samp_s.append(rng.choice(s[valid], 3000)); samp_b.append(rng.choice(b[valid], 3000))
TS, TB = np.percentile(np.concatenate(samp_s), 80), np.percentile(np.concatenate(samp_b), 95)
print("thresholds", TS, TB)

# ---------- pass 2: features
rows = []
for e, i, f in REC:
    nd, valid, s, b = maps(f); A = valid.sum()
    if A < 20000:
        continue
    vein = (s > TS) & valid
    sk = skeletonize(vein)
    lam = valid & ~ndimage.binary_dilation(vein, iterations=1)
    L, n = ndimage.label(lam)
    sz = np.bincount(L.ravel())[1:]
    # areoles: lamina patches not touching the valid-area border, >= 4 px
    border = ndimage.binary_dilation(~valid, iterations=1)
    touch = np.unique(L[border & (L > 0)])
    keep = np.setdiff1d(np.arange(1, n + 1), touch); ar = sz[keep - 1]; ar = ar[ar >= 4]
    maj = (b > TB) & valid
    Lm, nm = ndimage.label(maj)
    if nm:
        ext = ndimage.find_objects(Lm)
        lens = np.array([max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) for sl in ext])
        maj = np.isin(Lm, np.where(lens >= 60)[0] + 1)
    msk = skeletonize(maj)
    edt = ndimage.distance_transform_edt(maj)
    ndv = np.nan_to_num(nd, nan=np.nanmedian(nd[valid]))
    loc_sd = np.sqrt(np.maximum(ndimage.uniform_filter(ndv ** 2, 5) - ndimage.uniform_filter(ndv, 5) ** 2, 0))
    rows.append(dict(exp=e, id=i, area_px=A,
                     vein_frac=vein.sum() / A, vein_len=1000 * sk.sum() / A,
                     areole_n=1e4 * len(ar) / A, areole_area=np.median(ar) if len(ar) else np.nan,
                     major_frac=maj.sum() / A, major_len=1000 * msk.sum() / A,
                     major_width=2 * edt[msk].mean() if msk.sum() > 20 else np.nan,
                     vein_contrast=np.nanmedian(nd[lam]) - np.nanmedian(nd[sk]) if sk.sum() else np.nan,
                     ndvi_tex=np.median(loc_sd[lam])))
F = pd.DataFrame(rows)

# ---------- join disease, spectral leaf traits
ALL = []
for e, (res, mdir) in EXP.items():
    m = pd.read_csv(res / "blackbird/disk_measures.csv", dtype={"cond": str})
    ix = pd.read_csv(res / "pixel/indices.csv", dtype={"cond": str}); ix = ix[ix.dpi == "0 dpi"].drop_duplicates("id")
    sp = pd.read_csv(res / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values; X = sp.iloc[:, 5:].values.astype(float)
    band = lambda lo, hi: X[:, (wl >= lo) & (wl <= hi)].mean(1)
    sp2 = sp[["folder", "name"]].assign(NIR=band(760, 880), RE_ratio=band(745, 755) / band(700, 710))
    ix = ix.merge(sp2, on=["folder", "name"], how="left")
    k = m.merge(ix[["id", "NDVI", "CIgreen", "ARI", "PRI", "NIR", "RE_ratio", "frac_offangle", "tissue_px", "lesion_frac"]], on="id")
    k = k.merge(F[F.exp == e].drop(columns="exp"), on="id", how="left"); k["exp"] = e
    ALL.append(k)
D = pd.concat(ALL, ignore_index=True)
D.to_csv(out / "leaf_traits_0dpi.csv", index=False)

TRAITS = ["vein_frac", "vein_len", "areole_n", "areole_area", "major_frac", "major_len", "major_width", "vein_contrast",
          "ndvi_tex", "NIR", "NDVI", "CIgreen", "ARI", "PRI", "RE_ratio", "frac_offangle", "tissue_px", "lesion_frac"]


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = np.isfinite(p)
    if ok.sum():
        pp = p[ok]; o = np.argsort(pp); r = pp[o] * ok.sum() / np.arange(1, ok.sum() + 1)
        q[np.where(ok)[0][o]] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1)
    return q


res = []
for e in EXP:
    for by in ("hyphae_10dpi", "spores_10dpi"):
        for scope in ("resistant", "Chardonnay"):
            d = D[(D.exp == e) & ((D.group == "Chardonnay") == (scope == "Chardonnay"))].copy()
            d["cls"] = np.where(d[by] >= 50, 1, np.where(d[by] < 25, 0, np.nan))
            for t in TRAITS:
                x = d.dropna(subset=[t, by]).copy()
                x["z"] = (x[t] - x[t].mean()) / x[t].std()
                rec = dict(exp=e, split=by.split("_")[0], scope=scope, trait=t)
                c = x.dropna(subset=["cls"])
                rec["n_def"], rec["n_dis"] = int((c.cls == 0).sum()), int((c.cls == 1).sum())
                rec["mean_def"], rec["mean_dis"] = c[c.cls == 0][t].mean(), c[c.cls == 1][t].mean()
                try:
                    f = "z ~ cls + C(cond)" + (" + C(group)" if scope == "resistant" else "")
                    fit = smf.ols(f, c).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(c.leaf)[0]})
                    rec["disk_d"], rec["disk_p"] = fit.params["cls"], fit.pvalues["cls"]
                except Exception:
                    pass
                w = c.groupby(["leaf", "cls"])[t].mean().unstack().dropna()
                if len(w) >= 4 and w.shape[1] == 2:
                    dd = (w[1.0] - w[0.0]) / x[t].std()
                    rec["leaf_d"], rec["leaf_p"], rec["n_leaves"] = dd.mean(), stats.ttest_1samp(dd, 0).pvalue, len(w)
                gcols = ["cond"] + (["group"] if scope == "resistant" else [])
                rt = x[t] - x.groupby(gcols)[t].transform("mean"); rd = x[by] - x.groupby(gcols)[by].transform("mean")
                rec["rho"], rec["rho_p"] = stats.spearmanr(rt, rd)
                lv = x.groupby(["group", "leaf"])[[t, by]].mean().reset_index()
                if len(lv) >= 6:
                    a = lv[t] - lv.groupby("group")[t].transform("mean"); b_ = lv[by] - lv.groupby("group")[by].transform("mean")
                    rec["leaf_rho"], rec["leaf_rho_p"], rec["n_leaf_all"] = *stats.spearmanr(a, b_), len(lv)
                res.append(rec)
R = pd.DataFrame(res)
for col in ("disk_p", "leaf_p", "rho_p", "leaf_rho_p"):
    R[col.replace("_p", "_q")] = R.groupby(["exp", "split", "scope"])[col].transform(bh)
R.to_csv(out / "leaf_trait_tests.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
show = R[R.scope == "resistant"][["exp", "split", "trait", "n_def", "n_dis", "disk_d", "disk_p", "disk_q", "leaf_d", "leaf_p", "n_leaves", "rho", "rho_p", "leaf_rho", "leaf_rho_p"]]
print(show.round(3).to_string(index=False))
print(R[R.scope == "Chardonnay"][["exp", "split", "trait", "n_def", "n_dis", "disk_d", "disk_p", "rho", "rho_p"]].round(3).to_string(index=False))

"""Per genotype (vine), all isolates pooled: linear regression of the hyperspectral signal on BlackBird hyphae % at 6 dpi.

For every genotype x experiment x scan day (0, 1, 2, 3, 6 dpi):
  level   y = reflectance (or index) at that day      ~ a + b * hyphae_6dpi
  change  y = value at that day - value at 0 dpi      ~ a + b * hyphae_6dpi   (1, 2, 3, 6 dpi)
y per wavelength (5-nm bins of the pixel-route disk mean) and for a set of indices + NIR band + (0 dpi) leaf vein area.
Reported: slope per 10 % hyphae, R2, p (OLS, one disk = one point), BH-FDR within genotype x experiment x measure type.
  fig_r2_spectra_<exp>.png   signed R2 (sign of slope) per wavelength x day, one row per genotype; level and change
  fig_index_scatter.png      the key indices at 6 dpi (level) and change 0->6 vs hyphae 6 dpi, per genotype, both experiments
  regression_wavelengths.csv, regression_indices.csv
Usage: exp45_genotype_regression.py OUT
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

SA = Path("/path/to/analysis")
EXP = {"Exp4": SA / "Exp4_analysis/exp4_pipeline/results", "Exp5": SA / ("Exp5_analysis/exp5_pipeline/" + os.environ.get("EXP5_RESULTS", "results"))}
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}
VINES = ["Chardonnay", "Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash"]
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]
IDX = ["NIR", "NDVI", "CIgreen", "PRI", "ARI", "PSRI", "L*", "a*", "CIre", "SIPI"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
veins = pd.read_csv(SA / "Exp5_analysis/leaf_traits/leaf_traits_0dpi.csv")[["exp", "id", "vein_frac"]]


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = np.isfinite(p)
    if ok.sum():
        pp = p[ok]; o = np.argsort(pp); r = pp[o] * ok.sum() / np.arange(1, ok.sum() + 1)
        q[np.where(ok)[0][o]] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1)
    return q


def ols(x, Y):
    """x (n,), Y (n, k) -> slope per 10 %, r2, p for each column (NaN-safe per column)."""
    res = []
    for j in range(Y.shape[1]):
        y = Y[:, j]; ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 8:
            res.append((np.nan, np.nan, np.nan, int(ok.sum()))); continue
        r = stats.linregress(x[ok], y[ok]); res.append((10 * r.slope, r.rvalue ** 2, r.pvalue, int(ok.sum())))
    return np.array(res, float)


WL, IX = [], []
DATA = {}
for e, root in EXP.items():
    m = pd.read_csv(root / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    d = pd.read_csv(root / "pixel/indices.csv", dtype={"cond": str}); d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(root / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    BW = 5; nb = len(wl) // BW * BW; wlb = wl[:nb].reshape(-1, BW).mean(1)
    X = {t: pd.DataFrame(S[S.dpi == t].iloc[:, 4:].values.astype(float)[:, :nb].reshape(-1, nb // BW, BW).mean(2), index=S[S.dpi == t].id.values) for t in T}
    nir = (wlb >= 760) & (wlb <= 880)
    I = {}
    for t in T:
        x = d[d.dpi == t].set_index("id")[[c for c in IDX if c != "NIR"]].copy()
        x["NIR"] = X[t].iloc[:, nir].mean(1).reindex(x.index); I[t] = x[IDX]
    DATA[e] = (m, X, I, wlb)
    for v in VINES:
        ids = m.index[m.group == v]
        for t in T:
            for kind in ("level", "change"):
                if kind == "change" and t == "0 dpi": continue
                c = X[t].index.intersection(ids)
                if kind == "change": c = c.intersection(X["0 dpi"].index)
                Y = X[t].loc[c].values - (X["0 dpi"].loc[c].values if kind == "change" else 0)
                x = m.loc[c, "hyphae_6dpi"].values.astype(float)
                r = ols(x, Y)
                WL += [dict(exp=e, vine=v, dpi=t, kind=kind, wl=w, slope10=a, r2=b, p=p_, n=n) for w, (a, b, p_, n) in zip(wlb, r)]
                ci = I[t].index.intersection(ids)
                if kind == "change": ci = ci.intersection(I["0 dpi"].index)
                YI = I[t].loc[ci].values - (I["0 dpi"].loc[ci].values if kind == "change" else 0)
                r = ols(m.loc[ci, "hyphae_6dpi"].values.astype(float), YI)
                IX += [dict(exp=e, vine=v, dpi=t, kind=kind, measure=k, slope10=a, r2=b, p=p_, n=n) for k, (a, b, p_, n) in zip(IDX, r)]
        # 0 dpi leaf vein area
        vv = veins[veins.exp == e].set_index("id").vein_frac.reindex(ids)
        r = ols(m.loc[ids, "hyphae_6dpi"].values.astype(float), vv.values[:, None])[0]
        IX.append(dict(exp=e, vine=v, dpi="0 dpi", kind="level", measure="vein area (0 dpi)", slope10=r[0], r2=r[1], p=r[2], n=r[3]))
W = pd.DataFrame(WL); W["q"] = W.groupby(["exp", "vine", "kind"]).p.transform(bh); W.to_csv(out / "regression_wavelengths.csv", index=False)
R = pd.DataFrame(IX); R["q"] = R.groupby(["exp", "vine", "kind"]).p.transform(bh); R.to_csv(out / "regression_indices.csv", index=False)

# ---------- figure 1: signed R2 maps per experiment
cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
for e in EXP:
    fig, axs = plt.subplots(len(VINES), 2, figsize=(13, 11), sharex=True, gridspec_kw={"width_ratios": [5, 4]})
    for i, v in enumerate(VINES):
        for j, kind in enumerate(("level", "change")):
            ax = axs[i, j]; tt = T if kind == "level" else T[1:]
            w = W[(W.exp == e) & (W.vine == v) & (W.kind == kind)]
            Z = np.array([np.sign(w[w.dpi == t].slope10.values) * w[w.dpi == t].r2.values for t in tt])
            wl = w[w.dpi == tt[0]].wl.values
            im = ax.imshow(Z, aspect="auto", cmap=cmap, vmin=-0.5, vmax=0.5, extent=(wl[0], wl[-1], len(tt) - 0.5, -0.5), interpolation="nearest")
            Q = np.array([w[w.dpi == t].q.values for t in tt])
            for k in range(len(tt)):
                s = Q[k] < 0.05
                if s.any(): ax.scatter(wl[s], np.full(s.sum(), k), s=2, color=INK, marker="s", lw=0)
            ax.set_yticks(range(len(tt))); ax.set_yticklabels(tt if kind == "level" else [f"0→{t}" for t in tt], fontsize=7.5)
            n = int(w.n.max()) if len(w) else 0
            ax.set_title(f"{v} · {'level' if kind == 'level' else 'change from 0 dpi'} (n={n})", loc="left", fontsize=9)
            if i == len(VINES) - 1: ax.set_xlabel("wavelength (nm)")
    cb = fig.colorbar(im, ax=axs, shrink=0.35, pad=0.015); cb.set_label("R² × sign of slope\n(orange: higher with more hyphae)"); cb.outline.set_visible(False)
    fig.suptitle(f"{e}: reflectance vs BlackBird hyphae % at 6 dpi, per genotype (all isolates pooled). Black dots: FDR q < 0.05",
                 x=0.01, y=0.995, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(out / f"fig_r2_spectra_{e}.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# ---------- figure 2: key measures, scatter per genotype
KEY = [("NIR", "level", "6 dpi"), ("CIgreen", "level", "6 dpi"), ("CIgreen", "change", "6 dpi"), ("NIR", "level", "0 dpi")]
fig, axs = plt.subplots(len(KEY), len(VINES), figsize=(17, 12.5))
for i, (k, kind, t) in enumerate(KEY):
    for j, v in enumerate(VINES):
        ax = axs[i, j]; txt = []
        for e, (m, X, I, wl) in DATA.items():
            ids = m.index[m.group == v]; c = I[t].index.intersection(ids)
            if kind == "change": c = c.intersection(I["0 dpi"].index)
            y = I[t].loc[c, k] - (I["0 dpi"].loc[c, k] if kind == "change" else 0); x = m.loc[c, "hyphae_6dpi"]
            ax.scatter(x, y, s=12, color=ECOL[e], alpha=0.6, lw=0)
            ok = x.notna() & y.notna()
            if ok.sum() >= 8:
                r = stats.linregress(x[ok], y[ok]); xx = np.array([0, 100]); ax.plot(xx, r.intercept + r.slope * xx, color=ECOL[e], lw=1.6)
                txt.append(f"{e}: R²={r.rvalue ** 2:.2f}, p={r.pvalue:.0e}")
        ax.text(0.02, 0.98, "\n".join(txt), transform=ax.transAxes, fontsize=7, color=INK2, va="top")
        if i == 0: ax.set_title(v, loc="left")
        if j == 0: ax.set_ylabel(f"{k} {'change 0→' + t if kind == 'change' else 'at ' + t}")
        if i == len(KEY) - 1: ax.set_xlabel("hyphae at 6 dpi (%)")
        ax.set_xlim(-3, 103)
fig.legend([plt.Line2D([], [], color=ECOL[e], marker="o", lw=1.6) for e in EXP], list(EXP), loc="upper right", ncol=2, bbox_to_anchor=(0.995, 0.995))
fig.suptitle("Per genotype, all isolates pooled: linear regression on BlackBird hyphae at 6 dpi (one dot = one disk)", x=0.01, y=0.995, ha="left",
             fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out / "fig_index_scatter.png", dpi=130); plt.close(fig)

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
s = R[(R.kind == "level") & (R.dpi.isin(["0 dpi", "6 dpi"])) | ((R.kind == "change") & (R.dpi == "6 dpi"))]
p = s.assign(cell=lambda x: x.r2.round(2).astype(str) + np.where(x.slope10 > 0, "+", "−") + np.where(x.q < 0.05, "*", "")) \
     .pivot_table(index=["kind", "dpi", "measure"], columns=["vine", "exp"], values="cell", aggfunc="first")
print(p.to_string())

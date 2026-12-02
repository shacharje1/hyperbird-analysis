"""Which hyperspectral features track disease severity inside each genotype? Exp4 + Exp5, BlackBird hyphae % at 6 dpi.

Per genotype (all isolates pooled), per experiment, per scan day t, three versions of every feature y:
  level     y_t
  change    y_t - y_0dpi                                  (t = 1, 2, 3, 6 dpi)
  adjusted  residual of y_t ~ y_0dpi (OLS within genotype)  = what y_t says about disease beyond the disk's own 0 dpi value
Statistic: Spearman rho of the version with hyphae_6dpi (disks). Features: every index of the pipeline (indices.csv; disk
geometry columns dropped), reflectance in 10-nm bins, first derivative of reflectance in 10-nm bins.
Consistency over the 4 resistant genotypes x 2 experiments (Chardonnay reported, not counted: almost no spread in disease):
  mean_rho, n_same_sign (of 8, sign of mean), stouffer_z (rho -> Fisher z * sqrt(n-3), summed / sqrt(8)), min |rho|.
Multivariate: PLS regression (2-6 components chosen by inner CV) of hyphae_6dpi on the 10-nm spectrum, leaf-grouped 5-fold CV,
per genotype and experiment, for: spectrum at 0 dpi, at 6 dpi, change 0->6, and 6 dpi + 0 dpi together. Q2 = 1 - PRESS/SS.
Out: screen.csv (every feature x version x day x genotype x exp), consistency.csv, pls_q2.csv,
     fig_screen_top.png, fig_screen_spectra.png, fig_pls_q2.png
Usage: exp45_genotype_screen.py OUT [EXP5_RESULTS_DIRNAME]
"""
import sys, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
SA = Path("/path/to/analysis")
E5 = sys.argv[2] if len(sys.argv) > 2 else "results_2026-12-01"
EXP = {"Exp4": SA / "Exp4_analysis/exp4_pipeline/results", "Exp5": SA / "Exp5_analysis/exp5_pipeline" / E5}
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}
RES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash"]
VINES = RES + ["Chardonnay"]
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]
DROP = {"folder", "name", "group", "cond", "rep", "tissue_px", "folded", "circle_fill", "frac_offangle", "series", "id", "dpi", "session"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def load(root):
    m = pd.read_csv(root / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    d = pd.read_csv(root / "pixel/indices.csv", dtype={"cond": str}); d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(root / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    keep = (wl >= 420) & (wl <= 890); R = S.iloc[:, 4:].values.astype(float)[:, keep]; w = wl[keep]
    edges = np.arange(420, 891, 10); cen = edges[:-1] + 5
    B = np.column_stack([R[:, (w >= a) & (w < a + 10)].mean(1) for a in edges[:-1]])
    Dv = np.gradient(B, cen, axis=1) * 100  # reflectance change per 100 nm
    icol = [c for c in d.columns if c not in DROP and pd.api.types.is_numeric_dtype(d[c])]
    F = {}
    for t in T:
        s = S.dpi == t
        a = pd.DataFrame(B[s.values], index=S.id[s].values, columns=[f"R{int(c)}" for c in cen])
        b = pd.DataFrame(Dv[s.values], index=S.id[s].values, columns=[f"dR{int(c)}" for c in cen])
        c = d[d.dpi == t].set_index("id")[icol]
        F[t] = pd.concat([c, a, b], axis=1)
    return m, F, cen


D = {e: load(r) for e, r in EXP.items()}


def resid(y, x):
    ok = np.isfinite(y) & np.isfinite(x); r = np.full_like(y, np.nan)
    if ok.sum() > 5:
        b = np.polyfit(x[ok], y[ok], 1); r[ok] = y[ok] - np.polyval(b, x[ok])
    return r


rows = []
for e, (m, F, cen) in D.items():
    for v in VINES:
        ids = m.index[m.group == v]
        for t in T:
            c = F[t].index.intersection(ids); c0 = c.intersection(F["0 dpi"].index)
            h = m.loc[c, "hyphae_6dpi"].values.astype(float); h0 = m.loc[c0, "hyphae_6dpi"].values.astype(float)
            Y = F[t].loc[c]; Y0 = F[t].loc[c0]; X0 = F["0 dpi"].loc[c0]
            vers = {"level": (Y, h)}
            if t != "0 dpi":
                vers["change"] = (Y0 - X0, h0)
                vers["adjusted"] = (pd.DataFrame({k: resid(Y0[k].values, X0[k].values) for k in Y0.columns}, index=c0), h0)
            for ver, (YY, hh) in vers.items():
                for k in YY.columns:
                    y = YY[k].values.astype(float); ok = np.isfinite(y) & np.isfinite(hh)
                    if ok.sum() < 10 or np.nanstd(y[ok]) == 0: continue
                    r, p = stats.spearmanr(y[ok], hh[ok])
                    rows.append((e, v, t, ver, k, r, p, int(ok.sum())))
S = pd.DataFrame(rows, columns=["exp", "vine", "dpi", "version", "feature", "rho", "p", "n"])
S.to_csv(out / "screen.csv", index=False)

# ---------- consistency over resistant genotypes x experiments
R = S[S.vine.isin(RES)].copy()
R["z"] = np.arctanh(R.rho.clip(-0.999, 0.999)) * np.sqrt(R.n - 3)
g = R.groupby(["version", "dpi", "feature"])
C = g.agg(mean_rho=("rho", "mean"), k=("rho", "size"), stouffer_z=("z", lambda z: z.sum() / np.sqrt(len(z))),
          min_abs=("rho", lambda r: r.abs().min())).reset_index()
C["n_same_sign"] = g.rho.apply(lambda r: int((np.sign(r) == np.sign(r.mean())).sum())).values
for ex in EXP:
    C[f"rho_{ex}"] = R[R.exp == ex].groupby(["version", "dpi", "feature"]).rho.mean().reindex(pd.MultiIndex.from_frame(C[["version", "dpi", "feature"]])).values
ch = S[S.vine == "Chardonnay"].groupby(["version", "dpi", "feature"]).rho.mean()
C["rho_Chardonnay"] = ch.reindex(pd.MultiIndex.from_frame(C[["version", "dpi", "feature"]])).values
C["kind"] = np.where(C.feature.str.match(r"^dR\d"), "derivative", np.where(C.feature.str.match(r"^R\d"), "band", "index"))
C = C[C.k == 8].sort_values("stouffer_z", key=np.abs, ascending=False)
C.to_csv(out / "consistency.csv", index=False)
pd.set_option("display.width", 250)
for ver in ("level", "change", "adjusted"):
    for t in (["0 dpi", "6 dpi"] if ver == "level" else ["1 dpi", "3 dpi", "6 dpi"]):
        x = C[(C.version == ver) & (C.dpi == t)].head(12)
        print(f"\n== {ver} {t}"); print(x[["feature", "kind", "mean_rho", "n_same_sign", "stouffer_z", "min_abs", "rho_Exp4", "rho_Exp5", "rho_Chardonnay"]].round(2).to_string(index=False))

# ---------- figure 1: top features heat map, per version
cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
PAN = [("level", "6 dpi", "Level at 6 dpi"), ("change", "6 dpi", "Change 0→6 dpi"), ("adjusted", "6 dpi", "6 dpi adjusted for 0 dpi"),
       ("adjusted", "3 dpi", "3 dpi adjusted for 0 dpi")]
fig, axs = plt.subplots(1, 4, figsize=(19, 8.5))
cols = [(v, e) for v in VINES for e in EXP]
for ax, (ver, t, lab) in zip(axs, PAN):
    top = C[(C.version == ver) & (C.dpi == t) & (C.kind != "band")].head(18).feature.tolist()
    Z = np.array([[S[(S.version == ver) & (S.dpi == t) & (S.feature == f) & (S.vine == v) & (S.exp == e)].rho.mean() for v, e in cols] for f in top])
    ax.imshow(Z, cmap=cmap, vmin=-0.7, vmax=0.7, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]): ax.text(j, i, f"{Z[i, j]:+.2f}", ha="center", va="center", fontsize=6.3, color=SURF if abs(Z[i, j]) > 0.5 else INK2)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=7.5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"{v[:6]}\n{e}" for v, e in cols], fontsize=6.5, rotation=0)
    ax.axvline(7.5, color=SURF, lw=4); ax.set_title(lab, loc="left"); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
fig.suptitle("Spearman ρ with hyphae at 6 dpi inside each genotype: the 18 indices / derivative bands most consistent over the 4 resistant genotypes × 2 experiments",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.text(0.01, 0.01, "Orange: higher on more diseased disks. dR = slope of the spectrum (per 100 nm) at that wavelength. Chardonnay (right) not used for ranking.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(out / "fig_screen_top.png", dpi=140); plt.close(fig)

# ---------- figure 2: rho spectra per version (bands and derivative), each genotype, both experiments
fig, axs = plt.subplots(3, 3, figsize=(16, 10), sharex=True)
for i, (ver, t) in enumerate((("level", "6 dpi"), ("change", "6 dpi"), ("adjusted", "6 dpi"))):
    for j, (kind, pre) in enumerate((("band", "R"), ("derivative", "dR"))):
        ax = axs[i, j]
        for e in EXP:
            for v in RES:
                x = S[(S.version == ver) & (S.dpi == t) & (S.exp == e) & (S.vine == v) & S.feature.str.match(rf"^{pre}\d")]
                wl = x.feature.str.replace(pre, "").astype(int); ax.plot(wl, x.rho, color=ECOL[e], lw=1, alpha=0.6)
        cc = C[(C.version == ver) & (C.dpi == t) & (C.kind == kind)].assign(wl=lambda q: q.feature.str.replace(pre, "").astype(int)).sort_values("wl")
        ax.plot(cc.wl, cc.mean_rho, color=INK, lw=2.2)
        ax.axhline(0, color=INK2, lw=0.7); ax.set_ylim(-0.95, 0.95)
        ax.set_title(f"{ver} {t} · {'reflectance' if kind == 'band' else 'slope of the spectrum'}", loc="left", fontsize=9.5)
        if j == 0: ax.set_ylabel("ρ with hyphae 6 dpi")
        if i == 2: ax.set_xlabel("wavelength (nm)")
    ax = axs[i, 2]
    for e in EXP:
        for v in RES:
            x = S[(S.version == ver) & (S.dpi == t) & (S.exp == e) & (S.vine == v) & S.feature.str.match(r"^R\d")]
    zz = C[(C.version == ver) & (C.dpi == t) & (C.kind == "band")].assign(wl=lambda q: q.feature.str[1:].astype(int)).sort_values("wl")
    ax.bar(zz.wl, zz.n_same_sign, width=8, color=INK2, alpha=0.5)
    ax.set_ylim(0, 8.5); ax.set_ylabel("same sign (of 8)"); ax.set_title(f"{ver} {t} · agreement of the 8 (reflectance)", loc="left", fontsize=9.5)
    if i == 2: ax.set_xlabel("wavelength (nm)")
fig.legend([plt.Line2D([], [], color=ECOL[e], lw=1.5) for e in EXP] + [plt.Line2D([], [], color=INK, lw=2.2)],
           ["Exp4, one line per genotype", "Exp5, one line per genotype", "mean of the 8"], loc="upper right", ncol=3, bbox_to_anchor=(0.995, 0.975))
fig.suptitle("ρ of every wavelength with hyphae at 6 dpi inside each resistant genotype", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out / "fig_screen_spectra.png", dpi=140); plt.close(fig)

# ---------- PLS, leaf-grouped CV
def q2(X, y, grp):
    if len(np.unique(grp)) < 5 or len(y) < 20: return np.nan
    X = (X - X.mean(0)) / (X.std(0) + 1e-12); pred = np.full_like(y, np.nan)
    for tr, te in GroupKFold(5).split(X, y, grp):
        best, bk = -np.inf, 2
        for k in range(1, 7):
            inner = GroupKFold(min(4, len(np.unique(grp[tr])))); pr = np.full(len(tr), np.nan)
            for a, b in inner.split(X[tr], y[tr], grp[tr]):
                pr[b] = PLSRegression(k).fit(X[tr][a], y[tr][a]).predict(X[tr][b]).ravel()
            s = -np.nansum((pr - y[tr]) ** 2)
            if s > best: best, bk = s, k
        pred[te] = PLSRegression(bk).fit(X[tr], y[tr]).predict(X[te]).ravel()
    return 1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2)


Q = []
for e, (m, F, cen) in D.items():
    bands = [f"R{int(c)}" for c in cen]
    for v in VINES:
        ids = m.index[m.group == v]
        c = F["0 dpi"].index.intersection(F["6 dpi"].index).intersection(ids)
        A0, A6 = F["0 dpi"].loc[c, bands].values, F["6 dpi"].loc[c, bands].values
        y = m.loc[c, "hyphae_6dpi"].values.astype(float); grp = m.loc[c, "leaf"].values
        ok = np.isfinite(y) & np.isfinite(A0).all(1) & np.isfinite(A6).all(1)
        for nm, X in (("0 dpi", A0), ("6 dpi", A6), ("change 0→6", A6 - A0), ("0 + 6 dpi", np.hstack([A0, A6]))):
            Q.append(dict(exp=e, vine=v, input=nm, q2=q2(X[ok], y[ok], grp[ok]), n=int(ok.sum())))
Q = pd.DataFrame(Q); Q.to_csv(out / "pls_q2.csv", index=False)
print("\n== PLS Q2 (leaf-grouped CV)"); print(Q.pivot_table(index=["vine"], columns=["exp", "input"], values="q2").round(2).to_string())

fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
INP = ["0 dpi", "6 dpi", "change 0→6", "0 + 6 dpi"]; ICOL = ["#8a8984", "#eb6834", "#2a78d6", "#0b0b0b"]
for ax, e in zip(axs, EXP):
    x = Q[Q.exp == e]
    for k, (inp, col) in enumerate(zip(INP, ICOL)):
        vals = [x[(x.vine == v) & (x.input == inp)].q2.iloc[0] for v in VINES]
        ax.bar(np.arange(len(VINES)) + (k - 1.5) * 0.2, np.clip(vals, -0.3, None), width=0.18, color=col, label=inp)
    ax.axhline(0, color=INK2, lw=0.7); ax.set_xticks(range(len(VINES))); ax.set_xticklabels(VINES, fontsize=8)
    ax.set_title(f"{e} · PLS prediction of hyphae at 6 dpi (leaf-grouped CV)", loc="left"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("Q² (1 = perfect, 0 = no better than the mean)"); axs[1].legend(fontsize=8, title="spectrum used", title_fontsize=8)
fig.tight_layout(); fig.savefig(out / "fig_pls_q2.png", dpi=150); plt.close(fig)
print("ok")

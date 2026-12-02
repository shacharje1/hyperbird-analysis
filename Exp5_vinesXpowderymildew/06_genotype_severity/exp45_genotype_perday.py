"""Inside each genotype, per disk: severity vs every spectral feature, on each scan day separately and over time.

Severity per disk (BlackBird hyphae %, all isolates pooled within the genotype):
  hyphae_6dpi   hyphae % at 6 dpi
  rate          slope of a straight line through the disk's daily hyphae % (1-10 dpi), % per day
Features per disk: every pipeline index (~80), reflectance in 10-nm bins (R...), slope of the spectrum in 10-nm bins (dR...).
Columns tested: each scan day (0, 1, 2, 3, 6 dpi; the level that day) and two over-time summaries per disk:
  trend   slope of a straight line through the feature over the five scans (per day)
  mean    mean of the feature over the five scans
Statistic: Spearman rho, per genotype x experiment x severity measure x column; BH-FDR over all features within that cell.
Out: perday.csv (everything), perday_top.csv (top 10 per genotype x exp x severity x column),
     fig_perday_<severity>_<genotype>.png  (rows: features that are in the top 8 of any column in either experiment)
     fig_perday_counts.png                  (how many features pass FDR q < 0.05, per column, genotype, experiment)
Usage: exp45_genotype_perday.py OUT [EXP5_RESULTS_DIRNAME]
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

warnings.filterwarnings("ignore")
SA = Path("/path/to/analysis")
E5 = sys.argv[2] if len(sys.argv) > 2 else "results_2026-12-01"
EXP = {"Exp4": SA / "Exp4_analysis/exp4_pipeline/results", "Exp5": SA / "Exp5_analysis/exp5_pipeline" / E5}
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash", "Chardonnay"]
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; TN = np.array([0, 1, 2, 3, 6], float)
DELTA = ["Δ0→1", "Δ0→2", "Δ0→3", "Δ0→6"]; ADJ = ["adj 1", "adj 2", "adj 3", "adj 6"]
COLS = T + DELTA + ADJ + ["trend", "mean"]
SEV = {"rate": "severity index = hyphae progress rate (%/day, linear fit 1–10 dpi)", "spore_rate": "spore progress rate (%/day)", "hyphae_6dpi": "hyphae at 6 dpi"}
DROP = {"folder", "name", "group", "cond", "rep", "tissue_px", "folded", "circle_fill", "frac_offangle", "series", "id", "dpi", "session"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = np.isfinite(p)
    if ok.sum():
        pp = p[ok]; o = np.argsort(pp); r = pp[o] * ok.sum() / np.arange(1, ok.sum() + 1)
        q[np.where(ok)[0][o]] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1)
    return q


def load(root):
    m = pd.read_csv(root / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    bl = pd.read_csv(root / "blackbird/blackbird_long.csv").dropna(subset=["pct"])
    for kind, col in (("hyphae", "rate"), ("spores", "spore_rate")):
        b = bl[bl.kind == kind]
        m[col] = b.groupby("id").apply(lambda g: np.polyfit(g.dpi, g.pct, 1)[0] if g.dpi.nunique() >= 5 else np.nan).reindex(m.index)
    d = pd.read_csv(root / "pixel/indices.csv", dtype={"cond": str}); d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(root / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    keep = (wl >= 420) & (wl <= 890); R = S.iloc[:, 4:].values.astype(float)[:, keep]; w = wl[keep]
    edges = np.arange(420, 891, 10); cen = edges[:-1] + 5
    B = np.column_stack([R[:, (w >= a) & (w < a + 10)].mean(1) for a in edges[:-1]])
    Dv = np.gradient(B, cen, axis=1) * 100
    icol = [c for c in d.columns if c not in DROP and pd.api.types.is_numeric_dtype(d[c])]
    F = {}
    for t in T:
        s = (S.dpi == t).values
        F[t] = pd.concat([d[d.dpi == t].set_index("id")[icol],
                          pd.DataFrame(B[s], index=S.id[s].values, columns=[f"R{int(c)}" for c in cen]),
                          pd.DataFrame(Dv[s], index=S.id[s].values, columns=[f"dR{int(c)}" for c in cen])], axis=1)
    feats = F["0 dpi"].columns
    ids = F["0 dpi"].index
    for t in T[1:]: ids = ids.union(F[t].index)
    A = np.stack([F[t].reindex(index=ids, columns=feats).values.astype(float) for t in T], 2)  # disk x feature x day
    ok = np.isfinite(A)
    n = ok.sum(2); tm = np.where(ok, TN, np.nan)
    xm = np.nanmean(tm, 2, keepdims=True); ym = np.nanmean(A, 2, keepdims=True)
    slope = np.nansum((tm - xm) * (A - ym), 2) / np.nansum((tm - xm) ** 2, 2)
    slope[n < 4] = np.nan
    F["trend"] = pd.DataFrame(slope, index=ids, columns=feats)
    mean = np.nanmean(A, 2); mean[n < 4] = np.nan
    F["mean"] = pd.DataFrame(mean, index=ids, columns=feats)
    X0 = F["0 dpi"]
    for t, dn, an in zip(T[1:], DELTA, ADJ):
        c = F[t].index.intersection(X0.index); Xt = F[t].loc[c, feats]; Xb = X0.loc[c, feats]
        F[dn] = Xt - Xb
        R_ = pd.DataFrame(index=c, columns=feats, dtype=float)
        for k in feats:
            y = Xt[k].values.astype(float); x = Xb[k].values.astype(float); ok = np.isfinite(x) & np.isfinite(y)
            r = np.full(len(y), np.nan)
            if ok.sum() > 5 and np.std(x[ok]) > 0:
                bb = np.polyfit(x[ok], y[ok], 1); r[ok] = y[ok] - np.polyval(bb, x[ok])
            R_[k] = r
        F[an] = R_
    return m, F


rows = []
for e, root in EXP.items():
    m, F = load(root)
    for v in VINES:
        idv = m.index[m.group == v]
        for sv in SEV:
            for c in COLS:
                X = F[c].reindex(F[c].index.intersection(idv)); y = m.loc[X.index, sv].values.astype(float)
                for k in X.columns:
                    x = X[k].values.astype(float); ok = np.isfinite(x) & np.isfinite(y)
                    if ok.sum() < 10 or np.std(x[ok]) == 0: continue
                    r, p = stats.spearmanr(x[ok], y[ok]); rows.append((e, v, sv, c, k, r, p, int(ok.sum())))
P = pd.DataFrame(rows, columns=["exp", "vine", "severity", "column", "feature", "rho", "p", "n"])
P["q"] = P.groupby(["exp", "vine", "severity", "column"]).p.transform(bh)
P.to_csv(out / "perday.csv", index=False)
top = P.assign(a=P.rho.abs()).sort_values("a", ascending=False).groupby(["exp", "vine", "severity", "column"]).head(10).drop(columns="a")
top.sort_values(["severity", "vine", "exp", "column", "p"]).to_csv(out / "perday_top.csv", index=False)

# ---------- counts of FDR-significant features
cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
fig, axs = plt.subplots(len(SEV), 1, figsize=(15, 4.4 * len(SEV)))
for ax, sv in zip(axs, SEV):
    rws = [(v, e) for v in VINES for e in EXP]
    Z = np.array([[((P.exp == e) & (P.vine == v) & (P.severity == sv) & (P.column == c) & (P.q < 0.05)).sum() for c in COLS] for v, e in rws])
    ax.imshow(Z, cmap="Greys", aspect="auto", vmin=0, vmax=max(Z.max(), 1) * 1.4)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]): ax.text(j, i, str(Z[i, j]), ha="center", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS, fontsize=7.5); ax.set_yticks(range(len(rws))); ax.set_yticklabels([f"{v} · {e}" for v, e in rws], fontsize=8)
    ax.set_title(f"Features with FDR q < 0.05 · {SEV[sv]}", loc="left", fontsize=9.5); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
fig.suptitle("How many of the ~180 features correlate with severity, each genotype, each scan day and over time", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out / "fig_perday_counts.png", dpi=150); plt.close(fig)

# ---------- per genotype heat maps
for sv in SEV:
    for v in VINES:
        x = P[(P.vine == v) & (P.severity == sv)]
        sel = x.assign(a=x.rho.abs()).sort_values("a", ascending=False).groupby(["exp", "column"]).head(4).feature.unique().tolist()
        # order rows by mean rho over both experiments
        sel = sorted(sel, key=lambda f: x[x.feature == f].rho.mean())
        fig, axs = plt.subplots(1, 2, figsize=(19, max(5, 0.27 * len(sel) + 2)), sharey=True)
        for ax, e in zip(axs, EXP):
            Z = x[x.exp == e].pivot_table(index="feature", columns="column", values="rho").reindex(index=sel, columns=COLS)
            Q = x[x.exp == e].pivot_table(index="feature", columns="column", values="q").reindex(index=sel, columns=COLS)
            ax.imshow(Z.values, cmap=cmap, vmin=-0.8, vmax=0.8, aspect="auto")
            for i in range(Z.shape[0]):
                for j in range(Z.shape[1]):
                    z = Z.values[i, j]
                    if np.isfinite(z):
                        ax.text(j, i, f"{z:+.2f}{'*' if Q.values[i, j] < 0.05 else ''}", ha="center", va="center", fontsize=6.5,
                                color=SURF if abs(z) > 0.55 else INK2)
            for xv in (4.5, 8.5, 12.5): ax.axvline(xv, color=SURF, lw=4)
            ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS, fontsize=8); ax.set_yticks(range(len(sel))); ax.set_yticklabels(sel, fontsize=7.5)
            n = int(x[x.exp == e].n.max()) if len(x[x.exp == e]) else 0
            ax.set_title(f"{e} (n = {n} disks)", loc="left"); ax.tick_params(length=0)
            for s in ax.spines.values(): s.set_visible(False)
        fig.suptitle(f"{v}: Spearman ρ of each feature with {SEV[sv]}, per scan day and over time (* FDR q < 0.05)",
                     x=0.01, ha="left", fontsize=10.5, fontweight="bold")
        fig.text(0.01, 0.005, "Orange: higher on more diseased disks. Δ = change from 0 dpi; adj = value adjusted for the 0 dpi value of the disk; trend = slope over the five scans; mean = mean over the scans. "
                 "Rows: the 4 strongest features of every column in either experiment.", fontsize=7.5, color=INK2)
        fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(out / f"fig_perday_{sv}_{v}.png", dpi=130); plt.close(fig)

pd.set_option("display.width", 250)
for sv in SEV:
    print(f"\n######## {sv}")
    for v in VINES:
        for e in EXP:
            x = P[(P.vine == v) & (P.severity == sv) & (P.exp == e)]
            s = []
            for c in COLS:
                y = x[x.column == c].sort_values("p").head(1)
                if len(y): s.append(f"{c}: {y.feature.iloc[0]} {y.rho.iloc[0]:+.2f} [{int((x[x.column == c].q < 0.05).sum())}]")
            print(f"{v[:12]:12s} {e}: " + " | ".join(s))
print("ok")

"""Per-pixel PRI / PRIn hotspots (exp45_pixel_pri.py) vs the severity index, after vein normalisation.

Per genotype x experiment: partial Spearman, metric and severity both adjusted for isolate + vein density (as
exp45_vein_adjusted_days.py). Metrics per feature (PRI, PRIn, NDVI, NIR, redtrough, nirslope): within-disk spread
(sd, MAD, skew, p5, p95), local hotspots (frac_low/high, n_low/high = clusters per 10,000 px, res_sd) and the
lesion-free pixel mean. Columns: 0, 1, 2 dpi and changes 0->1, 0->2, 1->2.
Stouffer z over the 4 resistant genotypes, per experiment and pooled; BH within column.
Out (pixel_pri/stats/): partial.csv, stouffer.csv, fig_pixel_heatmap.png, fig_pixel_maps.png
Usage: exp45_pixel_pri_stats.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats
from statsmodels.stats.multitest import multipletests

SA = Path("/path/to/analysis/Exp5_analysis")
import os
PX = SA / "pixel_pri"; out = PX / os.environ.get("OUTNAME", "stats"); out.mkdir(parents=True, exist_ok=True)
src = open(SA / "exp45_genotype_perday.py").read(); src = src[:src.index("rows = []")]
ns = {}; exec(compile(src.replace("out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)", "out = None"), "perday", "exec"), ns)
LT = pd.read_csv(SA / "leaf_traits/leaf_traits_0dpi.csv")
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash", "Chardonnay"]; RES = VINES[:4]
FEATS = ["PRI", "PRIn", "NDVI", "NIR", "redtrough", "nirslope"]
MET = ["mean", "p50", "sd", "mad", "skew", "p5", "p95", "res_sd", "frac_low", "frac_high", "n_low", "n_high"]
COLS = ["0 dpi", "1 dpi", "2 dpi", "0→1", "0→2", "1→2"]


def resid(y, X):
    ok = np.isfinite(y) & np.isfinite(X).all(1); r = np.full(len(y), np.nan)
    if ok.sum() > X.shape[1] + 3:
        b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None); r[ok] = y[ok] - X[ok] @ b
    return r


rows, TAB = [], {}
for e in ("Exp4", "Exp5"):
    J = [json.loads(p.read_text()) for p in sorted((PX / e / "json").glob("*.json"))]
    J = pd.DataFrame([j for j in J if "error" not in j])
    J["id"] = J.name.str.extract(r"^(\d+)_")[0].astype(int)
    J["dpi"] = J.folder.str.extract(r"_(\d+)dpi")[0].astype(int)
    J = J[J.dpi <= int(os.environ.get("MAXDPI", 2))]
    cols = [f"{f}_{m}" for f in FEATS for m in MET]
    X = {f"{d} dpi": J[J.dpi == d].drop_duplicates("id").set_index("id")[cols] for d in (0, 1, 2)}
    for a, b in (("0 dpi", "1 dpi"), ("0 dpi", "2 dpi"), ("1 dpi", "2 dpi")):
        c = X[a].index.intersection(X[b].index); X[f"{a[0]}→{b[0]}"] = X[b].loc[c] - X[a].loc[c]
    TAB[e] = (J, X)
    m, _ = ns["load"](ns["EXP"][e])
    m = m.join(LT[LT.exp == e].set_index("id")[["vein_len"]], how="left")
    for v in VINES:
        d = m[(m.group == v) & m.rate.notna() & m.vein_len.notna()]
        Xv = np.column_stack([pd.get_dummies(d.cond, dtype=float).values, d.vein_len.values])
        ys = resid(d.rate.values, Xv)
        for col in COLS:
            if col not in X: continue
            Z = X[col].reindex(d.index)
            for f in Z.columns:
                x = Z[f].values.astype(float)
                if np.isfinite(x).sum() < 12 or np.nanstd(x) == 0: continue
                xr = resid(x, Xv); ok = np.isfinite(xr) & np.isfinite(ys)
                if ok.sum() < 12: continue
                rho, p = stats.spearmanr(xr[ok], ys[ok])
                rows.append(dict(exp=e, vine=v, column=col, feature=f, n=int(ok.sum()), rho=rho, p=p))
P = pd.DataFrame(rows); P.to_csv(out / "partial.csv", index=False)
R = P[P.vine.isin(RES)].copy(); R["z"] = np.sign(R.rho) * stats.norm.isf(R.p.clip(1e-300) / 2)


def stouffer(g):
    return pd.Series({"z": g.z.sum() / np.sqrt(len(g)), "cells": len(g), "k_pos": int(((g.p < .05) & (g.rho > 0)).sum()),
                      "k_neg": int(((g.p < .05) & (g.rho < 0)).sum()), "mean_rho": g.rho.mean()})


S = pd.concat([R.groupby(["exp", "column", "feature"]).apply(stouffer).reset_index(),
               R.groupby(["column", "feature"]).apply(stouffer).reset_index().assign(exp="pooled")])
S["p"] = 2 * stats.norm.sf(S.z.abs())
S["q"] = S.groupby(["exp", "column"]).p.transform(lambda p: multipletests(p, method="fdr_bh")[1])
S.to_csv(out / "stouffer.csv", index=False)

pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
print("n disks per exp x dpi:", {e: TAB[e][0].groupby("dpi").size().to_dict() for e in TAB})
print("\nFeatures with q < 0.05:")
print(S[S.q < .05].groupby(["column", "exp"]).size().unstack().reindex(COLS).fillna(0).astype(int).to_string())
for e in ("pooled", "Exp4", "Exp5"):
    print(f"\n######## {e}")
    for c in COLS:
        s = S[(S.exp == e) & (S.column == c)].sort_values("z", key=abs, ascending=False).head(8)
        tag = (lambda z, kp, kn: f"k{kp if z > 0 else kn}/{8 if e == 'pooled' else 4}")
        print(f"-- {c}: " + "; ".join(f"{f} z{z:+.1f} {tag(z, kp, kn)} q{q:.0e}" for f, z, kp, kn, q in zip(s.feature, s.z, s.k_pos, s.k_neg, s.q)))
x = S[S.feature.str.startswith(("PRI_", "PRIn_"))]
print("\nPRI / PRIn metrics, z by exp (pooled, Exp4, Exp5):")
print(x.pivot_table(index="feature", columns=["column", "exp"], values="z").reindex(columns=COLS, level=0).round(1).to_string())

# ---------- heatmap: Exp4 / Exp5 / pooled, all PRI/PRIn metrics + top other metrics
INK2, SURF = "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 8.5, "figure.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": INK2})
cm = LinearSegmentedColormap.from_list("bo", ["#2a78d6", "#a9c8ee", "#f1f0ec", "#f4b597", "#eb6834"])
Wp = S[S.exp == "pooled"].pivot(index="feature", columns="column", values="z").reindex(columns=COLS)
pri = [f for f in Wp.index if f.startswith(("PRI_", "PRIn_"))]
other = [f for f in Wp.abs().max(1).sort_values(ascending=False).index if f not in pri][:20]
rowsel = pri + other
fig, axs = plt.subplots(1, 3, figsize=(17, 15), sharey=True)
lim = 6
for ax, e in zip(axs, ("Exp4", "Exp5", "pooled")):
    w = S[S.exp == e].pivot(index="feature", columns="column", values="z").reindex(index=rowsel, columns=COLS)
    q = S[S.exp == e].pivot(index="feature", columns="column", values="q").reindex(index=rowsel, columns=COLS)
    im = ax.imshow(w.values, cmap=cm, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(w.shape[0]):
        for k in range(w.shape[1]):
            if np.isfinite(q.values[i, k]) and q.values[i, k] < 0.05:
                ax.text(k, i, f"{w.values[i, k]:+.1f}", ha="center", va="center", fontsize=6.3)
    ax.axhline(len(pri) - 0.5, color=INK2, lw=1.2); ax.axvline(2.5, color=INK2, lw=1.2)
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS); ax.set_yticks(range(len(rowsel))); ax.set_yticklabels(rowsel)
    ax.set_title(e, loc="left", fontweight="bold", fontsize=12, color={"Exp4": "#1baf7a", "Exp5": "#6250d6", "pooled": "#0b0b0b"}[e])
cb = fig.colorbar(im, ax=axs, shrink=0.4, pad=0.01); cb.set_label("Stouffer z over 4 resistant genotypes (+ = higher on more-diseased disks)")
fig.suptitle("Per-pixel metrics inside each disk vs severity, after vein normalisation (top block: all PRI / PRIn metrics; bottom: strongest other metrics; numbers where BH q < 0.05)",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.savefig(out / "fig_pixel_heatmap.png", dpi=115, bbox_inches="tight"); plt.close(fig)

if not all((TAB["Exp4"][0].dpi == d).any() for d in (1, 2)):
    print("maps skipped (1-2 dpi not run yet)"); print("ok"); raise SystemExit
# ---------- example PRIn maps: per resistant genotype, most vs least diseased disk (vein-normalised not needed here), 0/1/2 dpi
fig, axs = plt.subplots(4, 6, figsize=(15, 10.5))
for i, v in enumerate(RES):
    e = "Exp4"
    m, _ = ns["load"](ns["EXP"][e]); d = m[(m.group == v) & m.rate.notna()].rate
    J, _ = TAB[e]
    have = set(J[J.dpi == 0].id) & set(J[J.dpi == 1].id) & set(J[J.dpi == 2].id)
    d = d[d.index.isin(have)]
    for j, (lab_, did) in enumerate((("most diseased", d.idxmax()), ("least diseased", d.idxmin()))):
        for k, dp in enumerate((0, 1, 2)):
            ax = axs[i, j * 3 + k]
            r = J[(J.id == did) & (J.dpi == dp)].iloc[0]
            mp = np.load(PX / e / "maps" / f"{r.folder.replace('/', '__')}__{r['name']}.npz")["PRI"].astype(float)
            ax.imshow(mp, cmap="viridis", vmin=0.0, vmax=0.07); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{v[:13]} · {lab_} ({d[did]:.1f}%/d) · {dp} dpi", fontsize=7.5)
fig.suptitle("PRI maps inside the disk (Exp4, lesion pixels excluded), most vs least diseased disk per genotype, 0–2 dpi; colour 0–0.07",
             x=0.01, ha="left", fontweight="bold", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(out / "fig_pixel_maps.png", dpi=110); plt.close(fig)
print("ok")

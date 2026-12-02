"""After vein normalisation: which spectral signals track severity on each day, as change from 0 dpi, and between consecutive scans.

Per genotype x experiment, partial Spearman: feature and severity index both residualised on isolate + vein density (vein_len).
Columns: level 0/1/2/3/6 dpi; change from 0 dpi (0->1, 0->2, 0->3, 0->6); change between consecutive scans (1->2, 2->3, 3->6).
Summaries per column:
  per genotype: features with BH q < 0.05 (within genotype x exp x column); replicated = p < 0.05, same sign, both experiments
  across genotypes: Stouffer z over the 4 resistant genotypes x 2 experiments; k_same = cells with p < 0.05 in the main sign
Out (vein_adjusted/): days_partial.csv, days_summary.csv, days_replicated.csv, days_stouffer.csv, fig_days_heatmap.png
Usage: [ROOTS=green] exp45_vein_adjusted_days.py OUT   (ROOTS=green: lesion-free disk means)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

SA = Path("/path/to/analysis/Exp5_analysis")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
src = open(SA / "exp45_genotype_perday.py").read(); src = src[:src.index("rows = []")]
ns = {}; exec(compile(src.replace("out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)", "out = None"), "perday", "exec"), ns)
import os
if os.environ.get("ROOTS") == "green":  # lesion-free disk means (spectra_mean_green), see green_roots/
    ns["EXP"] = {e: SA / "green_roots" / e for e in ns["EXP"]}
DATA = {e: ns["load"](r) for e, r in ns["EXP"].items()}
LT = pd.read_csv(SA / "leaf_traits/leaf_traits_0dpi.csv")
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash", "Chardonnay"]; RES = VINES[:4]
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]
FROM0 = [("0 dpi", t) for t in T[1:]]; CONS = [("1 dpi", "2 dpi"), ("2 dpi", "3 dpi"), ("3 dpi", "6 dpi")]
lab = lambda a, b: f"{a.split()[0]}→{b.split()[0]}"
COLS = T + [lab(a, b) for a, b in FROM0] + [lab(a, b) for a, b in CONS[0:]]
KIND = {**{c: "level" for c in T}, **{lab(a, b): "from 0" for a, b in FROM0}, **{lab(a, b): "consecutive" for a, b in CONS}}


def resid(y, X):
    ok = np.isfinite(y) & np.isfinite(X).all(1); r = np.full(len(y), np.nan)
    if ok.sum() > X.shape[1] + 3:
        b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None); r[ok] = y[ok] - X[ok] @ b
    return r


rows = []
for e, (m, F) in DATA.items():
    m = m.join(LT[LT.exp == e].set_index("id")[["vein_len"]], how="left")
    X = {t: F[t] for t in T}
    for a, b in FROM0 + CONS:
        c = X[a].index.intersection(X[b].index); X[lab(a, b)] = X[b].loc[c] - X[a].loc[c, X[b].columns]
    for v in VINES:
        d = m[(m.group == v) & m.rate.notna() & m.vein_len.notna()]
        Xv = np.column_stack([pd.get_dummies(d.cond, dtype=float).values, d.vein_len.values])
        ys = resid(d.rate.values, Xv)
        for col in COLS:
            Z = X[col].reindex(d.index)
            for f in Z.columns:
                x = Z[f].values.astype(float)
                if np.isfinite(x).sum() < 12 or np.nanstd(x) == 0: continue
                xr = resid(x, Xv); ok = np.isfinite(xr) & np.isfinite(ys)
                rho, p = stats.spearmanr(xr[ok], ys[ok])
                rows.append(dict(exp=e, vine=v, column=col, kind=KIND[col], feature=f, n=int(ok.sum()), rho=rho, p=p))
P = pd.DataFrame(rows)
P["q"] = P.groupby(["exp", "vine", "column"]).p.transform(lambda p: multipletests(p.fillna(1), method="fdr_bh")[1])
P.to_csv(out / "days_partial.csv", index=False)

# replicated per genotype
a = P[P.exp == "Exp4"].set_index(["vine", "column", "feature"]); b = P[P.exp == "Exp5"].set_index(["vine", "column", "feature"])
j = a[["rho", "p"]].join(b[["rho", "p"]], lsuffix="4", rsuffix="5", how="inner")
j = j[(j.p4 < 0.05) & (j.p5 < 0.05) & (np.sign(j.rho4) == np.sign(j.rho5))].reset_index()
j["weaker"] = np.minimum(j.rho4.abs(), j.rho5.abs()); j = j.sort_values(["vine", "column", "weaker"], ascending=[True, True, False])
j.to_csv(out / "days_replicated.csv", index=False)

# Stouffer across resistant genotypes x experiments
R = P[P.vine.isin(RES)].copy()
R["z"] = np.sign(R.rho) * stats.norm.isf(R.p.clip(1e-300) / 2)
S = R.groupby(["column", "feature"]).agg(z=("z", lambda z: z.sum() / np.sqrt(len(z))), cells=("z", "size"),
                                         pos=("rho", lambda r: int(((r > 0)).sum())),
                                         mean_rho=("rho", "mean")).reset_index()
sig = R.assign(s=np.sign(R.rho)).groupby(["column", "feature"]).apply(
    lambda g: pd.Series({"k_pos": int(((g.p < 0.05) & (g.rho > 0)).sum()), "k_neg": int(((g.p < 0.05) & (g.rho < 0)).sum())})).reset_index()
S = S.merge(sig, on=["column", "feature"])
S["p_stouffer"] = 2 * stats.norm.sf(S.z.abs())
S["q_stouffer"] = S.groupby("column").p_stouffer.transform(lambda p: multipletests(p, method="fdr_bh")[1])
S["kind"] = S.column.map(KIND)
S.to_csv(out / "days_stouffer.csv", index=False)

# summary table per column
summ = []
for col in COLS:
    r = dict(column=col, kind=KIND[col])
    for v in VINES:
        for e in ("Exp4", "Exp5"):
            r[f"{v[:5]}_{e[-1]}"] = int(((P.vine == v) & (P.exp == e) & (P.column == col) & (P.q < 0.05)).sum())
        r[f"{v[:5]}_rep"] = int(((j.vine == v) & (j.column == col)).sum())
    s = S[S.column == col]; r["stouffer_q<0.05"] = int((s.q_stouffer < 0.05).sum())
    r["k>=5_same_sign"] = int(((s.k_pos >= 5) & (s.k_neg == 0) | (s.k_neg >= 5) & (s.k_pos == 0)).sum())
    summ.append(r)
SU = pd.DataFrame(summ); SU.to_csv(out / "days_summary.csv", index=False)

pd.set_option("display.width", 260); pd.set_option("display.max_rows", 400); pd.set_option("display.max_colwidth", 200)
print(SU.to_string(index=False))
print("\nTop features per column across genotypes (Stouffer, 4 resistant x 2 exps; k = cells p<0.05 in that sign of 8):")
for col in COLS:
    s = S[S.column == col].sort_values("z", key=abs, ascending=False).head(8)
    print(f"\n-- {col}: " + "; ".join(f"{f} z{z:+.1f} (k{kp if z > 0 else kn}/8, q{q:.0e})" for f, z, kp, kn, q in zip(s.feature, s.z, s.k_pos, s.k_neg, s.q_stouffer)))
print("\nReplicated in both experiments, per genotype (top 5 per column, rho Exp4/Exp5):")
for v in VINES:
    print(f"\n=== {v}")
    for col in COLS:
        x = j[(j.vine == v) & (j.column == col)]
        if len(x): print(f"  {col:>6} ({len(x):3d}): " + ", ".join(f"{f} {a_:+.2f}/{b_:+.2f}" for f, a_, b_ in zip(x.feature[:5], x.rho4[:5], x.rho5[:5])))

# ---------- heatmap: top features by max |Stouffer z| over columns
INK2, SURF = "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 8.5, "figure.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": INK2})
W = S.pivot(index="feature", columns="column", values="z").reindex(columns=COLS)
Q = S.pivot(index="feature", columns="column", values="q_stouffer").reindex(columns=COLS)
top = W.abs().max(1).sort_values(ascending=False).index[:40]
W, Q = W.loc[top], Q.loc[top]
# order rows: cluster by profile sign
order = W.fillna(0).apply(lambda r: (np.argmax(np.abs(r.values)), -r.values[np.argmax(np.abs(r.values))]), axis=1).sort_values().index
W, Q = W.loc[order], Q.loc[order]
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
cm = LinearSegmentedColormap.from_list("bo", ["#2a78d6", "#a9c8ee", "#f1f0ec", "#f4b597", "#eb6834"])
fig, ax = plt.subplots(figsize=(11, 14))
lim = np.nanmax(np.abs(W.values))
im = ax.imshow(W.values, cmap=cm, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
for i in range(W.shape[0]):
    for k in range(W.shape[1]):
        if np.isfinite(Q.values[i, k]) and Q.values[i, k] < 0.05:
            ax.text(k, i, f"{W.values[i, k]:+.1f}", ha="center", va="center", fontsize=6.5, color="#0b0b0b")
ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS, rotation=0)
ax.set_yticks(range(len(W))); ax.set_yticklabels(W.index)
for x0 in (4.5, 8.5): ax.axvline(x0, color=INK2, lw=1.2)
ax.text(2, -1.2, "value on the day", ha="center", fontweight="bold"); ax.text(6.5, -1.2, "change from 0 dpi", ha="center", fontweight="bold")
ax.text(10, -1.2, "change between scans", ha="center", fontweight="bold")
cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02); cb.set_label("Stouffer z (+ = higher on more-diseased disks)")
ax.set_title("After vein normalisation: features that track severity across the 4 resistant genotypes × 2 experiments\n"
             "(partial ρ, feature and severity adjusted for isolate + vein density; numbers shown where BH q < 0.05)",
             loc="left", fontweight="bold", pad=28)
fig.tight_layout(); fig.savefig(out / "fig_days_heatmap.png", dpi=130); plt.close(fig)
print("ok")

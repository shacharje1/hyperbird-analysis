"""Vein-normalised results split by experiment (reads vein_adjusted/days_partial.csv from exp45_vein_adjusted_days.py).

Per experiment: Stouffer z over the 4 resistant genotypes (partial rho, feature and severity adjusted for isolate + vein density),
BH over features within column; k = genotypes with p < 0.05 in that sign (of 4).
Out: days_stouffer_byexp.csv, fig_days_heatmap_byexp.png, printed top features per column per experiment.
Usage: exp45_vein_adjusted_byexp.py DIR
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats
from statsmodels.stats.multitest import multipletests

d = Path(sys.argv[1])
P = pd.read_csv(d / "days_partial.csv")
RES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash"]
COLS = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi", "0→1", "0→2", "0→3", "0→6", "1→2", "2→3", "3→6"]
R = P[P.vine.isin(RES)].copy()
R["z"] = np.sign(R.rho) * stats.norm.isf(R.p.clip(1e-300) / 2)
S = R.groupby(["exp", "column", "feature"]).agg(
    z=("z", lambda z: z.sum() / np.sqrt(len(z))), mean_rho=("rho", "mean"),
    k_pos=("rho", lambda r: 0), k_neg=("rho", lambda r: 0)).reset_index()
kk = R.groupby(["exp", "column", "feature"]).apply(lambda g: pd.Series({
    "k_pos": int(((g.p < 0.05) & (g.rho > 0)).sum()), "k_neg": int(((g.p < 0.05) & (g.rho < 0)).sum())})).reset_index()
S = S.drop(columns=["k_pos", "k_neg"]).merge(kk, on=["exp", "column", "feature"])
S["p"] = 2 * stats.norm.sf(S.z.abs())
S["q"] = S.groupby(["exp", "column"]).p.transform(lambda p: multipletests(p, method="fdr_bh")[1])
S.to_csv(d / "days_stouffer_byexp.csv", index=False)

print("Features with q < 0.05 per column:")
print(S[S.q < 0.05].groupby(["column", "exp"]).size().unstack().reindex(COLS).fillna(0).astype(int).to_string())
for e in ("Exp4", "Exp5"):
    print(f"\n######## {e}")
    for c in COLS:
        s = S[(S.exp == e) & (S.column == c)].sort_values("z", key=abs, ascending=False).head(8)
        print(f"-- {c}: " + "; ".join(f"{f} z{z:+.1f} k{kp if z > 0 else kn}/4 q{q:.0e}" for f, z, kp, kn, q in zip(s.feature, s.z, s.k_pos, s.k_neg, s.q)))

# heatmap: same rows for both experiments = union of top features by max |z| (pooled ranking over both)
W = {e: S[S.exp == e].pivot(index="feature", columns="column", values="z").reindex(columns=COLS) for e in ("Exp4", "Exp5")}
Q = {e: S[S.exp == e].pivot(index="feature", columns="column", values="q").reindex(columns=COLS) for e in ("Exp4", "Exp5")}
score = pd.concat([W[e].abs().max(1) for e in W], axis=1).min(1)  # features strong in BOTH experiments rank first
top = list(score.sort_values(ascending=False).index[:30])
for e in W:  # add each experiment's own strongest features not already in
    for f in W[e].abs().max(1).sort_values(ascending=False).index:
        if len(top) >= 30 + 6 * (list(W).index(e) + 1): break
        if f not in top: top.append(f)
M = (W["Exp4"].loc[top].fillna(0) + W["Exp5"].loc[top].fillna(0))
order = M.apply(lambda r: (int(np.argmax(np.abs(r.values))), -r.values[np.argmax(np.abs(r.values))]), axis=1).sort_values().index
INK2, SURF = "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 8.5, "figure.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": INK2})
cm = LinearSegmentedColormap.from_list("bo", ["#2a78d6", "#a9c8ee", "#f1f0ec", "#f4b597", "#eb6834"])
lim = max(np.nanmax(np.abs(W[e].loc[order].values)) for e in W)
fig, axs = plt.subplots(1, 2, figsize=(19, 15), sharey=True)
for ax, e in zip(axs, ("Exp4", "Exp5")):
    w, q = W[e].loc[order], Q[e].loc[order]
    im = ax.imshow(w.values, cmap=cm, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(w.shape[0]):
        for k in range(w.shape[1]):
            if np.isfinite(q.values[i, k]) and q.values[i, k] < 0.05:
                ax.text(k, i, f"{w.values[i, k]:+.1f}", ha="center", va="center", fontsize=6.3, color="#0b0b0b")
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    for x0 in (4.5, 8.5): ax.axvline(x0, color=INK2, lw=1.2)
    ax.text(2, -1.3, "value on the day", ha="center", fontweight="bold"); ax.text(6.5, -1.3, "change from 0 dpi", ha="center", fontweight="bold")
    ax.text(10, -1.3, "change between scans", ha="center", fontweight="bold")
    ax.set_title(e, loc="left", fontsize=13, fontweight="bold", pad=26, color={"Exp4": "#1baf7a", "Exp5": "#6250d6"}[e])
cb = fig.colorbar(im, ax=axs, shrink=0.45, pad=0.01); cb.set_label("Stouffer z over 4 resistant genotypes (+ = higher on more-diseased disks)")
fig.suptitle("After vein normalisation, each experiment on its own (partial ρ, feature and severity adjusted for isolate + vein density; numbers where BH q < 0.05)",
             x=0.01, ha="left", fontweight="bold", fontsize=11.5)
fig.savefig(d / "fig_days_heatmap_byexp.png", dpi=120, bbox_inches="tight"); plt.close(fig)
print("ok")

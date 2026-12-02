"""Exp5 as a repeat of Exp4: do the Blackbird phenotypes and the HyperBird-Blackbird link reproduce?

Like for like in both experiments, using only what is available for Exp5 today (HyperBird ROI spectra at 2 and 6 dpi):
  A  Blackbird accession x isolate cell means, Exp4 vs Exp5 (35 cells): Pearson r, Spearman rho, mean shift
  B  HyperBird index change 2 -> 6 dpi per disk vs Blackbird (hyphae 10 dpi, spores 10 dpi), within leaf
     (both centred on the leaf mean, leaves with >= 2 disks), Spearman; same computation for each experiment
  C  HyperBird cell means of the 2 -> 6 dpi index change, Exp4 vs Exp5 (35 cells)
Usage: exp5_vs_exp4.py EXP4_DIR EXP5_DIR OUT
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]
MEAS = ["hyphae_6dpi", "hyphae_10dpi", "hyphae_AUDPC", "spores_10dpi", "spores_AUDPC", "spor_ratio"]
ACOL = {"Chardonnay": "#2a78d6", "Karadzhandal": "#eb6834", "LateVavilov": "#1baf7a", "OlmoO35-11": "#8a5cd1", "SochalKaraKash": "#eda100"}
e4, e5, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
rep = open(out / "exp5_vs_exp4_report.txt", "w")


def P(*a):
    s = " ".join(str(x) for x in a); print(s); rep.write(s + "\n")


def load(d):
    m = pd.read_csv(d / "blackbird/out/disk_measures.csv", dtype={"cond": str})
    ix = pd.read_csv(d / "hb_out/indices.csv", dtype={"cond": str})
    w = ix[ix.dpi.isin(["2 dpi", "6 dpi"])].pivot_table(index="id", columns="dpi", values=IDX)
    ch = pd.DataFrame({i: w[(i, "6 dpi")] - w[(i, "2 dpi")] for i in IDX}).dropna()
    return m, ch.join(m.set_index("id"), how="inner")


(m4, c4), (m5, c5) = load(e4), load(e5)
P("A. Blackbird accession x isolate cell means, Exp4 vs Exp5")
P(f"   disks with a full series to 10 dpi: Exp4 {len(m4)}, Exp5 {len(m5)}")
g4, g5 = m4.groupby(["group", "cond"])[MEAS].mean(), m5.groupby(["group", "cond"])[MEAS].mean()
fig, axs = plt.subplots(1, 4, figsize=(17, 4.4))
for ax, y in zip(axs, ["hyphae_10dpi", "hyphae_AUDPC", "spores_10dpi", "spor_ratio"]):
    j = pd.concat([g4[y].rename("e4"), g5[y].rename("e5")], axis=1).dropna()
    for (g, c), r in j.iterrows():
        ax.scatter(r.e4, r.e5, color=ACOL[g], s=28); ax.annotate(c, (r.e4, r.e5), fontsize=6, xytext=(2, 2), textcoords="offset points")
    lim = [0, max(j.max()) * 1.05]; ax.plot(lim, lim, "k:", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(f"Exp4 {y}"); ax.set_ylabel(f"Exp5 {y}")
    ax.set_title(f"r = {stats.pearsonr(j.e4, j.e5)[0]:.2f}, rho = {stats.spearmanr(j.e4, j.e5)[0]:.2f}", fontsize=10)
for g, c in ACOL.items():
    axs[0].scatter([], [], color=c, label=g)
axs[0].legend(fontsize=7, frameon=False)
fig.suptitle("Blackbird, accession × isolate means: Exp5 against Exp4 (label = isolate, dotted = identical)", fontsize=11)
fig.tight_layout(); fig.savefig(out / "blackbird_exp5_vs_exp4.png", dpi=140); plt.close(fig)
for y in MEAS:
    j = pd.concat([g4[y].rename("e4"), g5[y].rename("e5")], axis=1).dropna()
    P(f"   {y:14s} cells={len(j)}  r={stats.pearsonr(j.e4, j.e5)[0]:+.2f}  rho={stats.spearmanr(j.e4, j.e5)[0]:+.2f}  "
      f"mean Exp4={j.e4.mean():7.2f}  Exp5={j.e5.mean():7.2f}")
P("\n   hyphae at 10 dpi (%), accession x isolate, Exp4 / Exp5:")
t = (g4.hyphae_10dpi.round(0).astype(int).astype(str) + " / " + g5.hyphae_10dpi.round(0).astype(int).astype(str)).unstack()
P(t.to_string())
P("\n   spores at 10 dpi (%), accession x isolate, Exp4 / Exp5:")
t = (g4.spores_10dpi.round(0).astype(int).astype(str) + " / " + g5.spores_10dpi.round(0).astype(int).astype(str)).unstack()
P(t.to_string())
d = (g5.hyphae_10dpi - g4.hyphae_10dpi)
P("\n   cells whose hyphae at 10 dpi differ by more than 25 points (Exp5 - Exp4):")
P(d[d.abs() > 25].round(0).to_string())
pd.concat([g4.add_suffix("_exp4"), g5.add_suffix("_exp5")], axis=1).to_csv(out / "cell_means_both.csv")


def within(c, x, y):
    s = c[["leaf", x, y]].dropna()
    s = s[s.groupby("leaf")[x].transform("size") >= 2]
    a, b = s[x] - s.groupby("leaf")[x].transform("mean"), s[y] - s.groupby("leaf")[y].transform("mean")
    r, p = stats.spearmanr(a, b)
    return r, p, len(s)


P("\nB. HyperBird index change 2 -> 6 dpi vs Blackbird, within leaf (Spearman; * p<0.05)")
rows = []
for y in ["hyphae_10dpi", "spores_10dpi"]:
    P(f"   -- {y}            Exp4            Exp5")
    for i in IDX:
        (r4, p4, n4), (r5, p5, n5) = within(c4, i, y), within(c5, i, y)
        rows.append(dict(measure=y, index=i, rho_exp4=r4, p_exp4=p4, n_exp4=n4, rho_exp5=r5, p_exp5=p5, n_exp5=n5))
        P(f"   {i:8s}  {r4:+.2f}{'*' if p4 < .05 else ' '} (n={n4})   {r5:+.2f}{'*' if p5 < .05 else ' '} (n={n5})"
          f"   {'same sign' if r4 * r5 > 0 else 'OPPOSITE'}")
B = pd.DataFrame(rows); B.to_csv(out / "index_change_2to6_vs_blackbird_both.csv", index=False)
for y, s in B.groupby("measure"):
    P(f"   agreement of the ten rho values between experiments, {y}: r = {stats.pearsonr(s.rho_exp4, s.rho_exp5)[0]:+.2f}")

P("\nC. HyperBird cell means of the 2 -> 6 dpi index change, Exp4 vs Exp5 (accession x isolate cells; and after removing accession means)")
h4, h5 = c4.groupby(["group", "cond"])[IDX].mean(), c5.groupby(["group", "cond"])[IDX].mean()
for i in IDX:
    j = pd.concat([h4[i].rename("e4"), h5[i].rename("e5")], axis=1).dropna()
    jc = j - j.groupby(level=0).transform("mean")
    P(f"   {i:8s} cells={len(j)}  r={stats.pearsonr(j.e4, j.e5)[0]:+.2f}   within accession r={stats.pearsonr(jc.e4, jc.e5)[0]:+.2f} (p={stats.pearsonr(jc.e4, jc.e5)[1]:.2g})"
      f"   mean change Exp4={j.e4.mean():+.4f} Exp5={j.e5.mean():+.4f}")
fig, axs = plt.subplots(2, 5, figsize=(18, 7))
for ax, i in zip(axs.ravel(), IDX):
    j = pd.concat([h4[i].rename("e4"), h5[i].rename("e5")], axis=1).dropna()
    for (g, c), r in j.iterrows():
        ax.scatter(r.e4, r.e5, color=ACOL[g], s=22)
    lo, hi = j.min().min(), j.max().max(); ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
    ax.set_title(f"{i}  r = {stats.pearsonr(j.e4, j.e5)[0]:.2f}", fontsize=10); ax.set_xlabel("Exp4"); ax.set_ylabel("Exp5")
fig.suptitle("HyperBird index change 2 → 6 dpi, accession × isolate means: Exp5 against Exp4 (colour = accession)", fontsize=11)
fig.tight_layout(); fig.savefig(out / "hb_change_2to6_exp5_vs_exp4.png", dpi=140); plt.close(fig)

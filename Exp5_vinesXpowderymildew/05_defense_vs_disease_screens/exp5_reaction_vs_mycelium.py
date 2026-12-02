"""Exp5: (1) the difference already present at the 0 dpi scan (taken shortly after inoculation), disease vs defense disks;
(2) is the 3->6 dpi pattern white mycelium, or a reaction of the host?

Groups (disk class from Blackbird hyphae at 10 dpi: disease >= 50 %, defense < 25 %):
  Chardonnay, disease        fully susceptible vine: mycelium spreads over the whole disk, no effective defense
  resistant vines, disease   Karadzhandal / LateVavilov / OlmoO35-11 / SochalKaraKash disks where the isolate succeeded
  resistant vines, defense   same vines, isolate failed
Mycelium test: Blackbird gives hyphae % at 3 and 6 dpi, so the growth of mycelium between the two HyperBird scans is known
per disk. If the spectral change were the white mycelium itself it should (a) appear on Chardonnay, where cover goes from
~25 % to ~95 %, and (b) scale with the hyphal increase on every vine.
Template fit: the resistant disease-minus-defense change spectrum is fitted with a 'white layer' template (1 - leaf
reflectance: a white scatterer adds most where the leaf is darkest) and a 'pigment loss' template (reflectance of pale
minus dark-green disks of the same accession at 0 dpi).
Usage: exp5_reaction_vs_mycelium.py DISK_MEASURES.csv BLACKBIRD_LONG.csv SPECTRA_MEAN.csv INDICES.csv OUTDIR
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

from design import TIMES

warnings.filterwarnings("ignore")
meas, bbl, sp_csv, ix_csv, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
rep = open(out / "reaction_vs_mycelium_report.txt", "w")


def P(*x):
    s = " ".join(str(v) for v in x); print(s); rep.write(s + "\n")


IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]
m = pd.read_csv(meas, dtype={"cond": str}).set_index("id")
m["cls"] = np.where(m.hyphae_10dpi >= 50, "disease", np.where(m.hyphae_10dpi < 25, "defense", "mid"))
b = pd.read_csv(bbl); b["p"] = 100 * b.inf / (b.inf + b.clr)
H = b[b.kind == "hyphae"].pivot_table(index="id", columns="dpi", values="p"); Sp = b[b.kind == "spores"].pivot_table(index="id", columns="dpi", values="p")
d = pd.read_csv(ix_csv, dtype={"cond": str}); d = d[d.id.isin(m.index)]
sp = pd.read_csv(sp_csv); wl = sp.columns[5:].astype(float).values
S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
X = {tp: pd.DataFrame(S[S.dpi == tp].iloc[:, 4:].values.astype(float), index=S[S.dpi == tp].id.values) for tp in TIMES}
for tp in TIMES:
    d.loc[d.dpi == tp, "VIS"] = X[tp].loc[d[d.dpi == tp].id].values[:, (wl >= 580) & (wl <= 660)].mean(1)
    d.loc[d.dpi == tp, "BLUE"] = X[tp].loc[d[d.dpi == tp].id].values[:, (wl >= 440) & (wl <= 480)].mean(1)
    d.loc[d.dpi == tp, "RED680"] = X[tp].loc[d[d.dpi == tp].id].values[:, (wl >= 670) & (wl <= 690)].mean(1)
    d.loc[d.dpi == tp, "NIR"] = X[tp].loc[d[d.dpi == tp].id].values[:, (wl >= 760) & (wl <= 880)].mean(1)
V = ["VIS", "BLUE", "RED680", "NIR", "a*", "L*", "CIgreen", "NDVI", "PSRI", "ARI"]
W = d.pivot_table(index="id", columns="dpi", values=V)
acc = sorted(m.group.unique()); res = [g for g in acc if g != "Chardonnay"]
SC, WC, CC = "#c0392b", "#2a78d6", "#6b3fa0"
ms = lambda A: (A.mean(0), A.std(0, ddof=1) / np.sqrt(len(A)))

# ---------- 1. the 0 dpi difference
t0 = TIMES[0]
fig, axs = plt.subplots(2, len(res), figsize=(4.0 * len(res), 6.4), sharex=True, sharey="row")
for j, g in enumerate(res):
    x = X[t0]; ids = {c: x.index.intersection(m.index[(m.group == g) & (m.cls == c)]) for c in ("disease", "defense")}
    for c, col in (("disease", SC), ("defense", WC)):
        mu, se = ms(x.loc[ids[c]].values); axs[0, j].plot(wl, mu, color=col, lw=1.3, label=f"{c} (n={len(ids[c])} disks)")
        axs[0, j].fill_between(wl, mu - se, mu + se, color=col, alpha=0.18, lw=0)
    axs[0, j].set_title(g, fontsize=10); axs[0, j].legend(fontsize=7.5, frameon=False, loc="upper left")
    ax = axs[1, j]
    ax.plot(wl, x.loc[ids["disease"]].values.mean(0) - x.loc[ids["defense"]].values.mean(0), color="#222", lw=1.4, label="all disks")
    k = m[(m.group == g) & (m.cls != "mid")]; k = k.loc[k.index.intersection(x.index)]
    gg = x.loc[k.index].groupby([k.leaf, k.cls]).mean()
    try:
        dl = (gg.xs("disease", level=1) - gg.xs("defense", level=1)).dropna()
        if len(dl) >= 3:
            mu, se = ms(dl.values); ax.plot(wl, mu, color="#e67e22", lw=1.4, label=f"same leaf only ({len(dl)} leaves)")
            ax.fill_between(wl, mu - se, mu + se, color="#e67e22", alpha=0.2, lw=0)
    except KeyError:
        pass
    ax.axhline(0, color="k", lw=0.5); ax.legend(fontsize=7.5, frameon=False, loc="lower left"); ax.set_xlabel("wavelength (nm)")
    for v in (550, 680, 720):
        ax.axvline(v, color="#bbb", lw=0.4, ls=":")
axs[0, 0].set_ylabel("reflectance at the 0 dpi scan"); axs[1, 0].set_ylabel("disease − defense, reflectance")
fig.suptitle("Exp5 – the difference already present at the 0 dpi scan (shortly after inoculation): disks that later develop disease vs disks that later defend", fontsize=10.5)
fig.tight_layout(); fig.savefig(out / "difference_at_0dpi.png", dpi=140); plt.close(fig)
P("1. Difference at the 0 dpi scan, disease minus defense (resistant vines; disk level, and same-leaf where >= 3 leaves)")
for ix in ["NIR", "VIS", "CIgreen", "NDVI", "ARI", "a*", "L*"]:
    line = f"   {ix:8s}"
    for g in res:
        v = W[(ix, t0)]; a_, b_ = v.reindex(m.index[(m.group == g) & (m.cls == "disease")]).dropna(), v.reindex(m.index[(m.group == g) & (m.cls == "defense")]).dropna()
        line += f"  {g[:6]} {a_.mean() - b_.mean():+.3f} (p={stats.mannwhitneyu(a_, b_)[1]:.2g})"
    P(line)

# ---------- 2. three groups, every interval
grp = {"Chardonnay, disease": (m.group == "Chardonnay") & (m.cls == "disease"),
       "resistant vines, disease": m.group.isin(res) & (m.cls == "disease"),
       "resistant vines, defense": m.group.isin(res) & (m.cls == "defense")}
gcol = dict(zip(grp, (CC, SC, WC)))
tn = {t: float(t.split()[0]) for t in TIMES}; INT = [(TIMES[i], TIMES[i + 1]) for i in range(len(TIMES) - 1)]
fig, axs = plt.subplots(1, len(INT), figsize=(4.3 * len(INT), 3.8), sharey=True)
for ax, (a0, a1) in zip(axs, INT):
    ids = X[a1].index.intersection(X[a0].index); D = (X[a1].loc[ids] - X[a0].loc[ids]) / (tn[a1] - tn[a0])
    for gname, sel in grp.items():
        ii = ids.intersection(m.index[sel]); mu, se = ms(D.loc[ii].values)
        hy = (H.loc[ii, int(tn[a1])].mean(), H.loc[ii, max(int(tn[a0]), 1)].mean())
        ax.plot(wl, mu, color=gcol[gname], lw=1.3, label=f"{gname} (n={len(ii)}; hyphae {hy[1]:.0f}→{hy[0]:.0f} %)")
        ax.fill_between(wl, mu - se, mu + se, color=gcol[gname], alpha=0.18, lw=0)
    ax.axhline(0, color="k", lw=0.5); ax.set_title(f"{a0.split()[0]}→{a1}" + (" (per day)" if tn[a1] - tn[a0] > 1 else ""), fontsize=10)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left"); ax.set_xlabel("wavelength (nm)")
axs[0].set_ylabel("change in reflectance per day")
fig.suptitle("Exp5 – day-to-day spectral change: susceptible vine under full mycelial cover vs resistant vines where the isolate succeeded or failed (mean ± SE; Blackbird hyphae cover in legend)", fontsize=10)
fig.tight_layout(); fig.savefig(out / "three_groups_daily_change.png", dpi=140); plt.close(fig)

a0, a1 = TIMES[-2], TIMES[-1]; h0, h1 = int(tn[a0]), int(tn[a1])
P(f"\n2. {a0} -> {a1}: change per day by group, with the growth of mycelium and spores over the same days (Blackbird)")
T = []
for gname, sel in grp.items():
    ii = m.index[sel]; r = dict(group=gname, n=int(sel.sum()), hyphae_3dpi=H.loc[ii, h0].mean(), hyphae_6dpi=H.loc[ii, h1].mean(), spores_6dpi=Sp.loc[ii, h1].mean())
    for v in V:
        r[v] = ((W[(v, a1)] - W[(v, a0)]) / (tn[a1] - tn[a0])).reindex(ii).mean()
    T.append(r)
T = pd.DataFrame(T).set_index("group"); T.round(4).T.to_csv(out / "three_groups_3to6dpi.csv"); P(T.round(4).T.to_string())
P("   p-values (Mann-Whitney on disks):")
for v in ["VIS", "BLUE", "RED680", "NIR", "a*", "L*", "CIgreen"]:
    dv = (W[(v, a1)] - W[(v, a0)]) / (tn[a1] - tn[a0]); g3 = [dv.reindex(m.index[s]).dropna() for s in grp.values()]
    P(f"   {v:8s} resistant disease vs defense p={stats.mannwhitneyu(g3[1], g3[2])[1]:.2g}   Chardonnay disease vs resistant disease p={stats.mannwhitneyu(g3[0], g3[1])[1]:.2g}"
      f"   Chardonnay disease vs resistant defense p={stats.mannwhitneyu(g3[0], g3[2])[1]:.2g}")

P(f"\n   Does the change scale with how much mycelium was added between {a0} and {a1}? Spearman rho with the hyphal increase (accession-centred)")
dh = (H[h1] - H[h0]).rename("dh")
for scope, sel in (("all vines", m.group.notna()), ("Chardonnay", m.group == "Chardonnay"), ("resistant vines", m.group.isin(res)), ("resistant vines, disease disks", grp["resistant vines, disease"])):
    line = f"   {scope:32s}"
    for v in ["VIS", "BLUE", "RED680", "a*", "L*", "CIgreen", "NIR"]:
        f = pd.concat([(W[(v, a1)] - W[(v, a0)]).rename("y"), dh, m.group], axis=1).loc[m.index[sel]].dropna()
        f[["y", "dh"]] = f[["y", "dh"]] - f.groupby("group")[["y", "dh"]].transform("mean")
        r = stats.spearmanr(f.y, f.dh); line += f"  {v} {r[0]:+.2f}{'*' if r[1] < 0.01 else ' '}"
    P(line + f"   (n={len(f)}, * p<0.01)")

# template fit of (resistant disease - defense) 3->6 change
ids = X[a1].index.intersection(X[a0].index); D = X[a1].loc[ids] - X[a0].loc[ids]
tgt = D.loc[ids.intersection(m.index[grp["resistant vines, disease"]])].values.mean(0) - D.loc[ids.intersection(m.index[grp["resistant vines, defense"]])].values.mean(0)
leaf = X[a0].loc[X[a0].index.intersection(m.index[m.group.isin(res)])].values.mean(0)
white = 1 - leaf
x0 = X[t0]; ci = W[("CIgreen", t0)].reindex(x0.index); gi = m.group.reindex(x0.index); rk = ci.groupby(gi).rank(pct=True)
ok = gi.isin(res).values
pale = x0[(rk < 1 / 3).values & ok].values.mean(0) - x0[(rk > 2 / 3).values & ok].values.mean(0)
vis = wl <= 720
def fit(cols, sel):
    A = np.column_stack(cols)[sel]; c, _ = nnls(A, tgt[sel]); pr = A @ c
    return c, 1 - ((tgt[sel] - pr) ** 2).sum() / ((tgt[sel] - tgt[sel].mean()) ** 2).sum()
P("\n   Shape of the resistant disease-minus-defense change (3->6 dpi), fitted in the visible range (400-720 nm), R2 about the mean:")
for name, cols in (("white layer only", [white]), ("pigment loss only", [pale]), ("both", [white, pale])):
    c, r2 = fit(cols, vis); P(f"      {name:18s} R2={r2:+.2f}  coefficients {np.round(c, 4)}")
fig, ax = plt.subplots(figsize=(7.5, 3.8))
sc = lambda v: v / np.abs(v[vis]).max()
ax.plot(wl, sc(tgt), color="#222", lw=1.6, label="observed: disease − defense change, 3→6 dpi (resistant vines)")
ax.plot(wl, sc(white), color="#888", lw=1.2, ls="--", label="expected from a white layer on the leaf (1 − leaf reflectance)")
ax.plot(wl, sc(pale), color="#1baf7a", lw=1.2, ls="--", label="expected from pigment loss (pale − dark-green disks, 0 dpi)")
ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("scaled to its largest visible value"); ax.legend(fontsize=7.5, frameon=False)
ax.set_title("Exp5 – is the 3→6 dpi pattern shaped like white mycelium or like pigment change?", fontsize=10)
fig.tight_layout(); fig.savefig(out / "mycelium_vs_pigment_shape.png", dpi=140); plt.close(fig)
rep.close()

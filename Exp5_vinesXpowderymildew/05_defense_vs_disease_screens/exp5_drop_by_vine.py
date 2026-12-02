"""Exp5: per vine, the 0->1 dpi near-infrared change under each isolate against the disease that isolate caused.

For each accession: mean NIR (760-880 nm) change 0->1 dpi per isolate, with mean hyphae and spores at 10 dpi.
Correlations per accession:
  isolate means        Spearman across the 7 isolates (n = 7, so only a strong link can be significant)
  disks                Spearman across all disks of the accession
  disks, within leaf   both variables centred on the leaf mean (same leaf, different isolates)
  each also without isolate 258.
Chardonnay is the control for scan order: every isolate causes disease there, so a trend of the drop along the scan
order in Chardonnay cannot be due to disease outcome.
Usage: exp5_drop_by_vine.py DISK_MEASURES.csv SPECTRA_MEAN.csv INDICES.csv OUTDIR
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

from design import TIMES

warnings.filterwarnings("ignore")
meas, sp_csv, ix_csv, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
rep = open(out / "drop_by_vine_report.txt", "w")


def P(*x):
    s = " ".join(str(v) for v in x); print(s); rep.write(s + "\n")


ISO = ["258", "281", "287", "288", "300", "301", "G19"]  # = scan order
ICOL = {"258": "#c0392b", "281": "#e67e22", "287": "#d4ac0d", "288": "#2a78d6", "300": "#4bb5c9", "301": "#7a7a7a", "G19": "#1baf7a"}
VINES = ["Chardonnay", "Karadzhandal", "OlmoO35-11", "LateVavilov", "SochalKaraKash"]
m = pd.read_csv(meas, dtype={"cond": str}).set_index("id")
d = pd.read_csv(ix_csv, dtype={"cond": str}); d = d[d.id.isin(m.index)]
sp = pd.read_csv(sp_csv); wl = sp.columns[5:].astype(float).values
S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
X = {tp: pd.DataFrame(S[S.dpi == tp].iloc[:, 4:].values.astype(float), index=S[S.dpi == tp].id.values) for tp in TIMES[:2]}
X = {tp: v[~v.index.duplicated()] for tp, v in X.items()}
band = lambda tp: X[tp].iloc[:, np.where((wl >= 760) & (wl <= 880))[0]].mean(1)
F = m[["group", "cond", "leaf", "hyphae_10dpi", "spores_10dpi"]].copy()
F["NIR0"] = band(TIMES[0]); F["dNIR"] = band(TIMES[1]) - F.NIR0
F = F.dropna(subset=["dNIR", "hyphae_10dpi"])

T = F.groupby(["group", "cond"]).agg(n=("dNIR", "size"), dNIR=("dNIR", "mean"), dNIR_se=("dNIR", "sem"), NIR0=("NIR0", "mean"),
                                     hyphae=("hyphae_10dpi", "mean"), hyphae_se=("hyphae_10dpi", "sem"),
                                     spores=("spores_10dpi", "mean"), spores_se=("spores_10dpi", "sem")).reset_index()
T.to_csv(out / "drop_by_vine_isolate.csv", index=False)
P("Mean 0->1 dpi NIR change, hyphae and spores at 10 dpi, per accession x isolate (isolates in scan order)")
for v in VINES:
    P("\n" + v); P(T[T.group == v].set_index("cond").loc[ISO, ["n", "dNIR", "dNIR_se", "hyphae", "spores"]].round(4).to_string())


def sr(x, y):
    k = x.notna() & y.notna()
    if k.sum() < 5 or np.ptp(x[k]) == 0 or np.ptp(y[k]) == 0:
        return np.nan, np.nan, int(k.sum())
    r, p = stats.spearmanr(x[k], y[k]); return r, p, int(k.sum())


rows = []
for v in VINES:
    for tag, drop in (("all isolates", None), ("without 258", "258")):
        f = F[(F.group == v) & (F.cond != drop)] if drop else F[F.group == v]
        t = T[(T.group == v) & (T.cond != drop)] if drop else T[T.group == v]
        c = f[["dNIR", "hyphae_10dpi", "spores_10dpi"]] - f.groupby("leaf")[["dNIR", "hyphae_10dpi", "spores_10dpi"]].transform("mean")
        order = t.cond.map({k: i for i, k in enumerate(ISO)})
        for meas_, tc, fc in (("hyphae", "hyphae", "hyphae_10dpi"), ("spores", "spores", "spores_10dpi")):
            for level, (r, p, n) in (("isolate means", sr(t.dNIR, t[tc])), ("disks", sr(f.dNIR, f[fc])), ("disks, within leaf", sr(c.dNIR, c[fc]))):
                rows.append(dict(vine=v, isolates=tag, measure=meas_, level=level, rho=r, p=p, n=n))
        r, p, n = sr(t.dNIR, order); rows.append(dict(vine=v, isolates=tag, measure="scan order", level="isolate means", rho=r, p=p, n=n))
R = pd.DataFrame(rows); R.to_csv(out / "drop_by_vine_correlations.csv", index=False)
P("\nSpearman correlation of the 0->1 dpi NIR change with disease (rho > 0: bigger drop goes with less disease)")
P(R.pivot_table(index=["vine", "isolates"], columns=["measure", "level"], values="rho", sort=False).round(2).to_string())
P("\np-values"); P(R.pivot_table(index=["vine", "isolates"], columns=["measure", "level"], values="p", sort=False).round(4).to_string())

fig, axs = plt.subplots(3, 5, figsize=(17, 10.5), sharey="row")
for j, v in enumerate(VINES):
    t = T[T.group == v].set_index("cond").loc[ISO]
    for r_, (col, se, lab) in enumerate((("hyphae", "hyphae_se", "hyphae at 10 dpi (%)"), ("spores", "spores_se", "spores at 10 dpi (%)"))):
        ax = axs[r_, j]
        for iso in ISO:
            ax.errorbar(t.loc[iso, col], t.loc[iso, "dNIR"], xerr=t.loc[iso, se], yerr=t.loc[iso, "dNIR_se"], fmt="o", ms=8, color=ICOL[iso], capsize=2, lw=0.9)
            ax.annotate(iso, (t.loc[iso, col], t.loc[iso, "dNIR"]), xytext=(6, 5), textcoords="offset points", fontsize=8, color=ICOL[iso])
        q = R[(R.vine == v) & (R.measure == col) & (R.level == "isolate means")].set_index("isolates")
        q2 = R[(R.vine == v) & (R.measure == col) & (R.level == "disks, within leaf")].set_index("isolates")
        ax.text(0.03, 0.04, f"isolate means: ρ={q.rho['all isolates']:+.2f} (p={q.p['all isolates']:.2f}); no 258: {q.rho['without 258']:+.2f}\n"
                            f"disks, same leaf: ρ={q2.rho['all isolates']:+.2f} (p={q2.p['all isolates']:.3f}); no 258: {q2.rho['without 258']:+.2f}",
                transform=ax.transAxes, fontsize=7.5, va="bottom", bbox=dict(fc="white", ec="#ccc", lw=0.5, alpha=0.9))
        ax.axhline(0, color="k", lw=0.5); ax.set_xlim(-5, 105); ax.set_xlabel(lab, fontsize=9); ax.tick_params(labelsize=8)
        if r_ == 0:
            ax.set_title(v, fontsize=11)
    ax = axs[2, j]
    ax.bar(range(7), t.dNIR, yerr=t.dNIR_se, color=[ICOL[i] for i in ISO], capsize=2, error_kw=dict(lw=0.8))
    for i_, iso in enumerate(ISO):
        ax.text(i_, ax.get_ylim()[1] if False else 0.0012, f"{t.loc[iso, 'hyphae']:.0f}%", ha="center", fontsize=7.5, color="#333")
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(7)); ax.set_xticklabels(ISO, fontsize=8); ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("isolate, in scan order (label: hyphae at 10 dpi)", fontsize=9)
for r_, lab in enumerate(("NIR change 0→1 dpi", "NIR change 0→1 dpi", "NIR change 0→1 dpi")):
    axs[r_, 0].set_ylabel(lab, fontsize=9)
fig.suptitle("Exp5 – first-day near-infrared change under each isolate against the disease it caused, per vine (mean ± SE over disks)", fontsize=12)
fig.tight_layout(); fig.savefig(out / "drop_by_vine.png", dpi=140); plt.close(fig)
rep.close()

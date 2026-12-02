"""Per-genotype findings from exp45_genotype_perday.py (severity index vs spectra) and exp45_force_groups.py (forced groups).

Severity index = per-disk linear-regression slope of BlackBird hyphae % over 1-10 dpi (also spores, and hyphae at 6 dpi).
For every genotype, column block (level on a day / change from 0 dpi / adjusted for 0 dpi / trend over the scans):
  n_sig_Exp4, n_sig_Exp5  features with FDR q < 0.05
  best_Exp4, best_Exp5    strongest feature
  replicated              features with p < 0.05 and the same sign in BOTH experiments for that genotype (sorted by the weaker |rho|)
Forced groups: for every genotype, the day x input x k where the groups match disease (hyphae 6/10 dpi, progress rate, spores, class).
Out: findings_severity.csv, findings_replicated.csv, findings_groups.csv, fig_findings_scatter.png
Usage: exp45_genotype_findings.py PERDAY_DIR FORCE_DIR OUT
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

pdir, fdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
P = pd.read_csv(pdir / "perday.csv")
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash", "Chardonnay"]
BLOCK = lambda c: "level" if c.endswith("dpi") else "change" if c.startswith("Δ") else "adjusted" if c.startswith("adj") else c
P["block"] = P.column.map(BLOCK)

rows, rep_rows = [], []
for sv in P.severity.unique():
    for v in VINES:
        for c in P.column.unique():
            x = P[(P.severity == sv) & (P.vine == v) & (P.column == c)]
            r = dict(severity=sv, vine=v, column=c, block=BLOCK(c))
            for e in ("Exp4", "Exp5"):
                y = x[x.exp == e]
                r[f"n_sig_{e}"] = int((y.q < 0.05).sum())
                b = y.loc[y.rho.abs().idxmax()] if len(y) else None
                r[f"best_{e}"] = f"{b.feature} {b.rho:+.2f}" if b is not None else ""
            a = x[x.exp == "Exp4"].set_index("feature"); b = x[x.exp == "Exp5"].set_index("feature")
            j = a[["rho", "p"]].join(b[["rho", "p"]], lsuffix="4", rsuffix="5", how="inner")
            j = j[(j.p4 < 0.05) & (j.p5 < 0.05) & (np.sign(j.rho4) == np.sign(j.rho5))]
            j = j.assign(weaker=np.minimum(j.rho4.abs(), j.rho5.abs())).sort_values("weaker", ascending=False)
            r["n_replicated"] = len(j)
            r["replicated_top"] = ", ".join(f"{f} ({a_:+.2f}/{b_:+.2f})" for f, a_, b_ in zip(j.index[:6], j.rho4[:6], j.rho5[:6]))
            rows.append(r)
            rep_rows += [dict(severity=sv, vine=v, column=c, block=BLOCK(c), feature=f, rho_Exp4=a_, rho_Exp5=b_, p_Exp4=p4, p_Exp5=p5)
                         for f, a_, b_, p4, p5 in zip(j.index, j.rho4, j.rho5, j.p4, j.p5)]
R = pd.DataFrame(rows); R.to_csv(out / "findings_severity.csv", index=False)
RR = pd.DataFrame(rep_rows); RR.to_csv(out / "findings_replicated.csv", index=False)

# ---------- forced groups: where do the groups match disease, per genotype
A = pd.read_csv(fdir / "assoc.csv")
DIS = ["hyphae 6 dpi", "hyphae 10 dpi", "progress rate", "spores 10 dpi", "class 10 dpi"]
g = A[(A.scope.isin(VINES)) & (A.variable.isin(DIS)) & (A.p < 0.005)]
g.to_csv(out / "findings_groups.csv", index=False)

pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 140); pd.set_option("display.max_rows", 500)
for sv in ["rate", "spore_rate"]:
    print(f"\n################ severity = {sv}")
    for v in VINES:
        x = R[(R.severity == sv) & (R.vine == v)]
        print(f"\n=== {v}")
        print(x[["column", "n_sig_Exp4", "best_Exp4", "n_sig_Exp5", "best_Exp5", "n_replicated", "replicated_top"]].to_string(index=False))
print("\n################ forced groups that match disease (p < 0.005), per genotype")
for v in VINES:
    x = g[g.scope == v].sort_values("stat", ascending=False)
    print(f"\n=== {v}: {len(x)} hits")
    if len(x):
        print(x[["exp", "dpi", "input", "k", "sizes", "variable", "stat"]].head(14).round(2).to_string(index=False))

# ---------- scatter: per genotype, the best replicated feature in each block vs the severity index
SA = Path("/path/to/analysis")
sys.argv = [sys.argv[0], str(pdir)]
import importlib.util
spec = importlib.util.spec_from_file_location("pd_", SA / "Exp5_analysis/exp45_genotype_perday.py")
src = open(SA / "Exp5_analysis/exp45_genotype_perday.py").read()
src = src[:src.index("rows = []")]
ns = {}; exec(compile(src.replace("out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)", "out = None"), "perday", "exec"), ns)
DATA = {e: ns["load"](r) for e, r in ns["EXP"].items()}
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}
BL = ["level", "change", "adjusted", "trend"]
fig, axs = plt.subplots(len(VINES), len(BL), figsize=(17, 17))
for i, v in enumerate(VINES):
    for j, bl in enumerate(BL):
        ax = axs[i, j]
        x = RR[(RR.severity == "rate") & (RR.vine == v) & (RR.block == bl)]
        if not len(x):
            ax.text(0.5, 0.5, "nothing significant\nin both experiments", ha="center", va="center", transform=ax.transAxes, color="#52514e", fontsize=8.5)
            ax.set_title(f"{v} · {bl}", loc="left", fontsize=9.5); continue
        x = x.assign(w=np.minimum(x.rho_Exp4.abs(), x.rho_Exp5.abs())).sort_values("w", ascending=False).iloc[0]
        for e, (m, F) in DATA.items():
            X = F[x.column]; ids = X.index.intersection(m.index[m.group == v])
            xx = X.loc[ids, x.feature].values.astype(float); yy = m.loc[ids, "rate"].values.astype(float)
            ok = np.isfinite(xx) & np.isfinite(yy)
            z = (xx[ok] - xx[ok].mean()) / xx[ok].std()
            ax.scatter(z, yy[ok], s=12, color=ECOL[e], alpha=0.65, lw=0, label=f"{e} ρ {stats.spearmanr(xx[ok], yy[ok])[0]:+.2f}")
        ax.set_title(f"{v} · {bl}: {x.feature} ({x.column})", loc="left", fontsize=9.5); ax.legend(fontsize=7.5)
        if j == 0: ax.set_ylabel("severity index (hyphae %/day)")
        if i == len(VINES) - 1: ax.set_xlabel("feature (z within experiment)")
fig.suptitle("Per genotype: the feature most consistently linked to the severity index in both experiments, for each kind of measure",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out / "fig_findings_scatter.png", dpi=120); plt.close(fig)
print("ok")

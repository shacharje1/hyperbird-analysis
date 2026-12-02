"""Was disease faster in one experiment? BlackBird hyphae (and spores) by dpi, Exp4 vs Exp5, per genotype.

Per genotype x experiment x dpi: mean and median hyphae %, share of disks with hyphae >= 5 %.
Onset: for disks that end diseased (hyphae >= 50 % at 10 dpi), the first dpi with hyphae >= 5 % (and >= 20 %).
Tests: Mann-Whitney Exp4 vs Exp5 per genotype x dpi (all disks), and on onset day.
Out (progress_compare/): progress_by_dpi.csv, onset.csv, fig_progress_compare.png
Usage: exp45_progress_compare.py OUT
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SA = Path("/path/to/analysis/Exp5_analysis")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
src = open(SA / "exp45_genotype_perday.py").read(); src = src[:src.index("rows = []")]
ns = {}; exec(compile(src.replace("out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)", "out = None"), "perday", "exec"), ns)
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash", "Chardonnay"]
B = []
for e, r in ns["EXP"].items():
    b = pd.read_csv(r / "blackbird/blackbird_long.csv").dropna(subset=["pct"]); b["exp"] = e; B.append(b)
B = pd.concat(B); B = B[B.group.isin(VINES)]
H = B[B.kind == "hyphae"].pivot_table(index=["exp", "group", "cond", "id"], columns="dpi", values="pct")
SP = B[B.kind == "spores"].pivot_table(index=["exp", "group", "cond", "id"], columns="dpi", values="pct")
D = sorted(H.columns)

rows = []
for (e, v), g in H.groupby(level=["exp", "group"]):
    for d in D:
        x = g[d].dropna(); s = SP.loc[g.index.intersection(SP.index), d].dropna() if d in SP.columns else pd.Series(dtype=float)
        rows.append(dict(exp=e, vine=v, dpi=d, n=len(x), mean=x.mean(), median=x.median(), frac_ge5=(x >= 5).mean(),
                         frac_ge20=(x >= 20).mean(), spores_mean=s.mean()))
PR = pd.DataFrame(rows)
tst = []
for v in VINES:
    for d in D:
        a = H.loc[("Exp4", v)][d].dropna(); b = H.loc[("Exp5", v)][d].dropna()
        tst.append(dict(vine=v, dpi=d, p_mw=stats.mannwhitneyu(a, b).pvalue))
PR = PR.merge(pd.DataFrame(tst), on=["vine", "dpi"])
PR.to_csv(out / "progress_by_dpi.csv", index=False)


def first(row, thr):
    hit = [d for d in D if np.isfinite(row[d]) and row[d] >= thr]
    return hit[0] if hit else np.nan


H2 = H.copy()
H2["final"] = H2[10]
dis = H2[H2.final >= 50].copy()
dis["onset5"] = dis.apply(lambda r: first(r, 5), axis=1); dis["onset20"] = dis.apply(lambda r: first(r, 20), axis=1)
ON = dis[["onset5", "onset20"]].reset_index(); ON.to_csv(out / "onset.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print("Mean hyphae % by dpi (Exp4 / Exp5), all disks; * = Mann-Whitney p < 0.01")
for v in VINES:
    x = PR[PR.vine == v].pivot(index="dpi", columns="exp", values="mean")
    p = PR[(PR.vine == v) & (PR.exp == "Exp4")].set_index("dpi").p_mw
    print(f"{v:15s} " + "  ".join(f"{d}:{x.loc[d, 'Exp4']:.0f}/{x.loc[d, 'Exp5']:.0f}{'*' if p[d] < 0.01 else ''}" for d in D))
print("\nShare of disks with hyphae >= 5 % (Exp4 / Exp5)")
for v in VINES:
    x = PR[PR.vine == v].pivot(index="dpi", columns="exp", values="frac_ge5")
    print(f"{v:15s} " + "  ".join(f"{d}:{x.loc[d, 'Exp4']:.2f}/{x.loc[d, 'Exp5']:.2f}" for d in D[:7]))
print("\nOnset in disks that end diseased (>= 50 % at 10 dpi): median first dpi with >= 5 % and >= 20 %")
for v in VINES:
    r = []
    for e in ("Exp4", "Exp5"):
        x = ON[(ON.exp == e) & (ON.group == v)]
        r.append(f"{e}: n {len(x)}, ≥5% {x.onset5.median():.0f} (mean {x.onset5.mean():.1f}), ≥20% {x.onset20.median():.0f} (mean {x.onset20.mean():.1f})")
    a = ON[(ON.exp == "Exp4") & (ON.group == v)].onset5.dropna(); b = ON[(ON.exp == "Exp5") & (ON.group == v)].onset5.dropna()
    p = stats.mannwhitneyu(a, b).pvalue if len(a) > 2 and len(b) > 2 else np.nan
    print(f"{v:15s} " + " | ".join(r) + f" | p {p:.3g}")

# ---------- figure
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
fig, axs = plt.subplots(3, len(VINES), figsize=(19, 11), sharex=True)
for j, v in enumerate(VINES):
    for e in ("Exp4", "Exp5"):
        g = H.loc[(e, v)]; dd = g[g[10] >= 50]
        mu = g[D].mean(); se = g[D].sem()
        axs[0, j].plot(D, mu, color=ECOL[e], lw=2, marker="o", ms=3.5, label=f"{e} (n={len(g)})")
        axs[0, j].fill_between(D, mu - se, mu + se, color=ECOL[e], alpha=0.15, lw=0)
        mu = dd[D].mean(); se = dd[D].sem()
        axs[1, j].plot(D, mu, color=ECOL[e], lw=2, marker="o", ms=3.5, label=f"{e} (n={len(dd)})")
        axs[1, j].fill_between(D, mu - se, mu + se, color=ECOL[e], alpha=0.15, lw=0)
        x = PR[(PR.vine == v) & (PR.exp == e)]
        axs[2, j].plot(x.dpi, x.frac_ge5 * 100, color=ECOL[e], lw=2, marker="o", ms=3.5, label=e)
    p = PR[(PR.vine == v) & (PR.exp == "Exp4")].set_index("dpi").p_mw
    for d in D:
        if p[d] < 0.01: axs[0, j].text(d, axs[0, j].get_ylim()[1] * 0.97 if False else 102, "*", ha="center", color=INK2)
    for i in range(3):
        ax = axs[i, j]; ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_ylim(-3, 106)
        for hb in (1, 2, 3, 6): ax.axvline(hb, color=GRID, lw=0.8, ls=":")
        ax.legend(fontsize=7.5, loc="upper left")
    axs[0, j].set_title(v, loc="left", fontsize=11)
    axs[2, j].set_xlabel("dpi"); axs[2, j].set_xticks(D)
axs[0, 0].set_ylabel("hyphae % (all disks)\nmean ± SE")
axs[1, 0].set_ylabel("hyphae % (disks ending\n≥ 50 % at 10 dpi)")
axs[2, 0].set_ylabel("% of disks with\nhyphae ≥ 5 %")
fig.suptitle("Disease progress by day, Exp4 vs Exp5 (BlackBird hyphae). * = Mann-Whitney p < 0.01; dotted lines = HyperBird scan days 1, 2, 3, 6",
             x=0.01, ha="left", fontweight="bold", fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(out / "fig_progress_compare.png", dpi=125); plt.close(fig)
print("ok")

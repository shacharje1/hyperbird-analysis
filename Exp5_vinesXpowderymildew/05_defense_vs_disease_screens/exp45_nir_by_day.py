"""NIR (760-880 nm) LEVEL at each scan day, defended vs diseased disks, Exp4 and Exp5 (levels, not day-to-day deltas).

Class from BlackBird hyphae at 10 dpi (diseased >= 50 %, defended < 25 %), resistant vines (no Chardonnay), pixel route.
Only disks scanned on all five days are used, so every day's mean is over the same disks.
  1  NIR level per class and day (mean +- SE over disks), all resistant vines and inside each vine
  2  same leaf: defended mean minus diseased mean per leaf, at each day (one-sample t over leaves)
  3  shape of the time course inside each class: paired tests between scan days over disks
     (0->1 first drop, 1->2 rebound, 2->3, 3->6 second rise?)
Usage: exp45_nir_by_day.py OUT
"""
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SA = Path("/path/to/analysis")
EXP = {"Exp4": SA / "Exp4_analysis/exp4_pipeline/results", "Exp5": SA / ("Exp5_analysis/exp5_pipeline/" + os.environ.get("EXP5_RESULTS", "results"))}
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; TN = [0, 1, 2, 3, 6]
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash"]
INK2, GRID, SURF = "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rep = open(out / "nir_by_day_report.txt", "w")


def P(*a):
    s = " ".join(str(x) for x in a); print(s); rep.write(s + "\n")


D = {}
for e, r in EXP.items():
    m = pd.read_csv(r / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    d = pd.read_csv(r / "pixel/indices.csv", dtype={"cond": str}); d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(r / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values; nir = (wl >= 760) & (wl <= 880)
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    N = pd.DataFrame({t: pd.Series(S[S.dpi == t].iloc[:, 4:].values.astype(float)[:, nir].mean(1), index=S[S.dpi == t].id.values) for t in T})
    m = m.join(N)
    m["cls"] = np.where(m.hyphae_10dpi >= 50, "diseased", np.where(m.hyphae_10dpi < 25, "defended", "mid"))
    n_all = len(m)
    m = m[(m.group != "Chardonnay")]
    full = m.dropna(subset=T)
    P(f"{e}: resistant-vine disks with BlackBird to 10 dpi {len(m)}; scanned on all five days {len(full)}; "
      f"defended {int((full.cls == 'defended').sum())}, diseased {int((full.cls == 'diseased').sum())}, 25-50 % (left out) {int((full.cls == 'mid').sum())}")
    D[e] = full[full.cls != "mid"]

P("\n1. NIR level per day (mean over the same disks every day)")
rows = []
for e, m in D.items():
    for scope in ["all resistant vines"] + VINES:
        x = m if scope == "all resistant vines" else m[m.group == scope]
        for c in ("defended", "diseased"):
            v = x[x.cls == c][T]
            if len(v) < 3:
                continue
            rows.append(dict(exp=e, scope=scope, cls=c, n=len(v), **{t: v[t].mean() for t in T}, **{t + " se": v[t].sem() for t in T}))
L = pd.DataFrame(rows); L.to_csv(out / "nir_levels.csv", index=False)
P(L[["exp", "scope", "cls", "n"] + T].round(4).to_string(index=False))

P("\n2. Same leaf, defended minus diseased NIR at each day (leaves carrying both classes)")
G = {}
for e, m in D.items():
    g = m.groupby(["leaf", "cls"])[T].mean().unstack("cls").dropna()
    diff = pd.DataFrame({t: g[(t, "defended")] - g[(t, "diseased")] for t in T})
    G[e] = diff
    for t in T:
        tt = stats.ttest_1samp(diff[t], 0)
        P(f"   {e} {t}: gap {diff[t].mean():+.4f} ± {diff[t].sem():.4f}  ({len(diff)} leaves, {int((diff[t] > 0).sum())} with defended higher)  p={tt.pvalue:.3g}")
    for a, b in (("0 dpi", "1 dpi"), ("0 dpi", "3 dpi"), ("0 dpi", "6 dpi"), ("3 dpi", "6 dpi")):
        tt = stats.ttest_rel(diff[b], diff[a])
        P(f"      does the gap change {a} -> {b}?  {(diff[b] - diff[a]).mean():+.4f}  p={tt.pvalue:.3g}")

P("\n3. Shape inside each class: paired change between scan days over disks (level differences, all resistant vines)")
for e, m in D.items():
    for c in ("defended", "diseased"):
        v = m[m.cls == c]
        s = f"   {e} {c:9s} n={len(v):3d}: "
        for a, b in zip(T[:-1], T[1:]):
            tt = stats.ttest_rel(v[b], v[a]); dd = (v[b] - v[a]).mean()
            s += f"{a.split()[0]}→{b.split()[0]} {dd:+.4f}{'*' if tt.pvalue < 0.05 else ' '}  "
        tt = stats.ttest_rel(v["6 dpi"], v["0 dpi"]); s += f"| 0→6 {(v['6 dpi'] - v['0 dpi']).mean():+.4f} (p={tt.pvalue:.2g})"
        P(s)
P("   * = p<0.05 paired t over disks. Scans exist only at 0, 1, 2, 3, 6 dpi: nothing between 3 and 6, nothing after 6.")
P("\n   per vine, defended disks, level by day and the 1 dpi dip relative to 0 and 2 dpi:")
for e, m in D.items():
    for v_ in VINES:
        v = m[(m.cls == "defended") & (m.group == v_)]
        if len(v) >= 5:
            P(f"   {e} {v_:15s} n={len(v):3d}: " + "  ".join(f"{v[t].mean():.4f}" for t in T))

fig, axs = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1, 1, 1]})
ax = axs[0]
for e, m in D.items():
    for c, ls, fc in (("defended", "--", SURF), ("diseased", "-", ECOL[e])):
        v = m[m.cls == c][T]
        ax.errorbar(TN, v.mean(), v.sem(), color=ECOL[e], ls=ls, lw=1.8, capsize=2)
        ax.scatter(TN, v.mean(), s=34, facecolor=fc, edgecolor=ECOL[e], lw=1.5, zorder=3, label=f"{e} {c} (n={len(v)})")
ax.set_xticks(TN); ax.set_xlabel("dpi"); ax.set_ylabel("NIR reflectance (760–880 nm)"); ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_title("A · NIR level, all resistant vines", loc="left"); ax.legend(fontsize=7.5, loc="center right")
ax = axs[1]
for e, m in D.items():
    for c in ("defended", "diseased"):
        v = m[m.cls == c][T]; rel = v.sub(v["0 dpi"], axis=0)
        ax.errorbar(TN, rel.mean(), rel.sem(), color=ECOL[e], ls="--" if c == "defended" else "-", lw=1.8, capsize=2)
        ax.scatter(TN, rel.mean(), s=34, facecolor=SURF if c == "defended" else ECOL[e], edgecolor=ECOL[e], lw=1.5, zorder=3)
ax.axhline(0, color=INK2, lw=0.6); ax.set_xticks(TN); ax.set_xlabel("dpi"); ax.set_ylabel("NIR relative to the disk's own first scan"); ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_title("B · same curves, each disk set to 0 at the first scan (shape only)", loc="left")
ax = axs[2]
for o, (e, g) in enumerate(G.items()):
    x = np.array(TN) + (o - 0.5) * 0.12
    ax.errorbar(x, g.mean(), g.sem(), color=ECOL[e], lw=1.8, marker="o", ms=5, capsize=2, label=f"{e} ({len(g)} leaves)")
ax.axhline(0, color=INK2, lw=0.6); ax.set_xticks(TN); ax.set_xlabel("dpi"); ax.set_ylabel("NIR, defended minus diseased, same leaf"); ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_title("C · gap inside the same leaf at each day", loc="left"); ax.legend(fontsize=8)
fig.suptitle("NIR at each scan day: defended disks are higher from the first scan, dip at 1 dpi, and do not rise above their first-scan level by 6 dpi",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.text(0.01, 0.005, "Mean ± SE. Only disks scanned on all five days. Class from BlackBird hyphae at 10 dpi (defended < 25 %, diseased ≥ 50 %). Resistant vines only.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.93)); fig.savefig(out / "fig_nir_by_day.png", dpi=150); plt.close(fig)

"""NIR (760-880 nm): defended minus diseased at each scan day, and whether that gap grows, shrinks or stays the same.
No comparison to the first day: the gap is computed separately on every day; its trend = slope of the gap over dpi.
Three ways: all disks (unpaired), inside each vine, inside the same leaf (leaves carrying both classes).
Usage: exp45_nir_gap_by_day.py OUT"""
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
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; TN = np.array([0, 1, 2, 3, 6.])
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash"]
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rep = open(out / "nir_gap_report.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); rep.write(s + "\n")
slope = lambda y: np.polyfit(TN, y, 1)[0]
D, rows, LG = {}, [], {}
for e, r in EXP.items():
    m = pd.read_csv(r / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    d = pd.read_csv(r / "pixel/indices.csv", dtype={"cond": str}); d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(r / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values; nir = (wl >= 760) & (wl <= 880)
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    N = pd.DataFrame({t: pd.Series(S[S.dpi == t].iloc[:, 4:].values.astype(float)[:, nir].mean(1), index=S[S.dpi == t].id.values) for t in T})
    m = m.join(N); m["cls"] = np.where(m.hyphae_10dpi >= 50, "diseased", np.where(m.hyphae_10dpi < 25, "defended", "mid"))
    m = m[(m.group != "Chardonnay") & (m.cls != "mid")].dropna(subset=T); D[e] = m
    P(f"\n===== {e}: {int((m.cls=='defended').sum())} defended, {int((m.cls=='diseased').sum())} diseased disks (resistant vines, scanned on all five days)")
    P("Gap = defended minus diseased NIR on that day")
    P(f"{'':28s}" + "".join(f"{t:>10s}" for t in T) + "   slope/day   trend")
    for scope in ["all disks"] + VINES:
        x = m if scope == "all disks" else m[m.group == scope]
        a, b = x[x.cls == "defended"][T], x[x.cls == "diseased"][T]
        if min(len(a), len(b)) < 5:
            P(f"{scope:28s} too few disks in one class (defended {len(a)}, diseased {len(b)})"); continue
        gap = a.mean() - b.mean()
        # bootstrap the slope of the gap over disks
        rng = np.random.default_rng(0)
        bs = [slope(a.values[rng.integers(0, len(a), len(a))].mean(0) - b.values[rng.integers(0, len(b), len(b))].mean(0)) for _ in range(4000)]
        lo, hi = np.percentile(bs, [2.5, 97.5]); sl = slope(gap.values)
        verdict = "grows" if lo > 0 else "shrinks" if hi < 0 else "no trend"
        P(f"{scope + f' ({len(a)}/{len(b)})':28s}" + "".join(f"{g:+10.4f}" for g in gap) + f"   {sl:+.4f} [{lo:+.4f}, {hi:+.4f}]  {verdict}")
        rows.append(dict(exp=e, scope=scope, n_def=len(a), n_dis=len(b), **gap.to_dict(), slope_per_day=sl, lo=lo, hi=hi, trend=verdict))
    g = m.groupby(["leaf", "cls"])[T].mean().unstack("cls").dropna()
    diff = pd.DataFrame({t: g[(t, "defended")] - g[(t, "diseased")] for t in T}); LG[e] = diff
    sl = diff.apply(lambda r_: slope(r_.values), axis=1); tt = stats.ttest_1samp(sl, 0)
    pv = [stats.ttest_1samp(diff[t], 0).pvalue for t in T]
    verdict = "grows" if tt.pvalue < .05 and sl.mean() > 0 else "shrinks" if tt.pvalue < .05 else "no trend"
    P(f"{f'same leaf ({len(diff)} leaves)':28s}" + "".join(f"{v:+10.4f}" for v in diff.mean()) + f"   {sl.mean():+.4f} (p={tt.pvalue:.2g})  {verdict}")
    P(f"{'   p, gap differs from 0':28s}" + "".join(f"{v:10.3g}" for v in pv))
    P(f"{'   leaves w/ defended higher':28s}" + "".join(f"{int((diff[t] > 0).sum()):>7d}/{len(diff)}" for t in T))
    P(f"   gap at 6 dpi as a share of the gap at 0 dpi (same leaf): {100 * diff['6 dpi'].mean() / diff['0 dpi'].mean():.0f} %; "
      f"per-leaf correlation of the gap at 0 and 6 dpi r = {stats.pearsonr(diff['0 dpi'], diff['6 dpi'])[0]:.2f}")
    rows.append(dict(exp=e, scope="same leaf", n_def=len(diff), **diff.mean().to_dict(), slope_per_day=sl.mean(), trend=verdict))
pd.DataFrame(rows).to_csv(out / "nir_gap_by_day.csv", index=False)

fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for e, m in D.items():
    a, b = m[m.cls == "defended"][T], m[m.cls == "diseased"][T]
    axs[0].errorbar(TN, a.mean() - b.mean(), np.sqrt(a.sem() ** 2 + b.sem() ** 2), color=ECOL[e], marker="o", lw=1.8, capsize=2, label=f"{e} ({len(a)} vs {len(b)} disks)")
    axs[1].errorbar(TN + (0.05 if e == "Exp5" else -0.05), LG[e].mean(), LG[e].sem(), color=ECOL[e], marker="o", lw=1.8, capsize=2, label=f"{e} ({len(LG[e])} leaves)")
    for v, ls in zip(VINES, ["-", "--", ":", "-."]):
        x = m[m.group == v]; a, b = x[x.cls == "defended"][T], x[x.cls == "diseased"][T]
        if min(len(a), len(b)) >= 5:
            axs[2].plot(TN, a.mean() - b.mean(), color=ECOL[e], ls=ls, marker="o", ms=4, lw=1.5, label=f"{e} {v} ({len(a)}/{len(b)})")
for ax, t in zip(axs, ["A · all disks", "B · inside the same leaf", "C · inside each vine"]):
    ax.axhline(0, color="#52514e", lw=0.6); ax.set_xticks(TN); ax.set_xlabel("dpi"); ax.set_title(t, loc="left", fontweight="bold", fontsize=10)
    ax.set_ylabel("NIR, defended minus diseased"); ax.legend(fontsize=7.5, frameon=False); ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("NIR gap between defended and diseased disks at each scan day (mean ± SE)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(out / "fig_nir_gap_by_day.png", dpi=150)

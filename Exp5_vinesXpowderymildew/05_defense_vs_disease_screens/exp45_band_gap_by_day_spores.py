"""Every band: no-spore minus sporulating reflectance at each scan day, and whether that gap grows, shrinks or stays the same.
Same method as exp45_nir_gap_by_day.py (no comparison to the first day; gap computed per day; trend = slope of gap over dpi).
Bands: blue 450-490, green 545-555, red 660-680, red edge 700-740, NIR 760-880 nm. Also the whole gap spectrum per day.
Class from BlackBird spores at 10 dpi (no spores < 1 %, sporulating >= 10 %; 1-10 % left out); resistant vines; disks scanned on all five days.
Usage: exp45_band_gap_by_day.py OUT"""
import sys, os
DROP = [v for v in os.environ.get("DROP_EXP5", "").split(",") if v]; NOTE = (" — Exp5 without " + " and ".join(DROP)) if DROP else ""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SA = Path("/path/to/analysis")
EXP = {"Exp4": SA / "Exp4_analysis/exp4_pipeline/results", "Exp5": SA / "Exp5_analysis/exp5_pipeline" / os.environ.get("EXP5_RESULTS", "results")}
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; TN = np.array([0, 1, 2, 3, 6.])
TCOL = dict(zip(T, ["#2a78d6", "#1baf7a", "#eda100", "#eb6834", "#b0214a"]))
BANDS = {"blue 450–490": (450, 490), "green 545–555": (545, 555), "red 660–680": (660, 680), "red edge 700–740": (700, 740), "NIR 760–880": (760, 880)}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rep = open(out / "band_gap_report.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); rep.write(s + "\n")
slope = lambda y: np.polyfit(TN, y, 1)[0]
rows, RES, SPEC = [], {}, {}
for e, r in EXP.items():
    m = pd.read_csv(r / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    d = pd.read_csv(r / "pixel/indices.csv", dtype={"cond": str}); d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(r / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    X = {t: pd.DataFrame(S[S.dpi == t].iloc[:, 4:].values.astype(float), index=S[S.dpi == t].id.values) for t in T}
    m["cls"] = np.where(m.spores_10dpi >= 10, "sporulating", np.where(m.spores_10dpi < 1, "no spores", "mid"))
    m = m[(m.group != "Chardonnay") & (m.cls != "mid") & ~m.group.isin(DROP if e == "Exp5" else [])]
    ids = m.index[[all(i in X[t].index for t in T) for i in m.index]]; m = m.loc[ids]
    lc = m.groupby("leaf").cls.nunique(); both = lc.index[lc == 2]
    P(f"\n===== {e}: {int((m.cls=='no spores').sum())} no-spore, {int((m.cls=='sporulating').sum())} sporulating disks; {len(both)} leaves carry both classes")
    P("Gap = no-spore minus sporulating reflectance on that day; (%) = gap as a share of the mean reflectance of that band")
    P(f"{'':38s}" + "".join(f"{t:>10s}" for t in T) + "   slope/day            trend")
    # whole-spectrum same-leaf gap, 5 nm bins
    BW = 8; nb = len(wl) // BW; wlb = wl[: nb * BW].reshape(nb, BW).mean(1)
    def leafgap(V):
        g = V.groupby([m.leaf, m.cls]).mean().unstack(level=1)
        g = g.loc[both]
        return g.xs("no spores", axis=1, level=1) - g.xs("sporulating", axis=1, level=1)
    SPEC[e] = (wlb, {t: leafgap(pd.DataFrame(X[t].loc[ids].values[:, : nb * BW].reshape(len(ids), nb, BW).mean(2), index=ids)) for t in T})
    for bn, (lo_, hi_) in BANDS.items():
        k = (wl >= lo_) & (wl <= hi_)
        B = pd.DataFrame({t: X[t].loc[ids].iloc[:, np.where(k)[0]].mean(1) for t in T})
        a, b = B[m.cls == "no spores"], B[m.cls == "sporulating"]; lvl = B.values.mean()
        gap = a.mean() - b.mean(); rng = np.random.default_rng(0)
        bs = [slope(a.values[rng.integers(0, len(a), len(a))].mean(0) - b.values[rng.integers(0, len(b), len(b))].mean(0)) for _ in range(3000)]
        lo, hi = np.percentile(bs, [2.5, 97.5]); v1 = "grows" if (lo > 0) == (gap.mean() > 0) and lo * hi > 0 else "shrinks" if lo * hi > 0 else "no trend"
        P(f"{bn + ', all disks':38s}" + "".join(f"{g:+10.4f}" for g in gap) + f"   {slope(gap.values):+.4f} [{lo:+.4f}, {hi:+.4f}]  {v1}")
        P(f"{'   (%)':38s}" + "".join(f"{100 * g / lvl:+10.1f}" for g in gap))
        diff = leafgap(B); sl = diff.apply(lambda r_: slope(r_.values), axis=1); tt = stats.ttest_1samp(sl, 0)
        pv = [stats.ttest_1samp(diff[t], 0).pvalue for t in T]
        v2 = "no trend" if tt.pvalue >= .05 else ("grows" if (sl.mean() > 0) == (diff.values.mean() > 0) else "shrinks")
        P(f"{bn + f', same leaf ({len(diff)})':38s}" + "".join(f"{v:+10.4f}" for v in diff.mean()) + f"   {sl.mean():+.4f} (p={tt.pvalue:.2g})           {v2}")
        P(f"{'   (%)':38s}" + "".join(f"{100 * v / lvl:+10.1f}" for v in diff.mean()))
        P(f"{'   p, gap differs from 0':38s}" + "".join(f"{v:10.3g}" for v in pv))
        P(f"{'   leaves with no-spore higher':38s}" + "".join(f"{int((diff[t] > 0).sum()):>7d}/{len(diff)}" for t in T))
        RES[(e, bn)] = (gap, np.sqrt(a.sem() ** 2 + b.sem() ** 2), diff, len(a), len(b))
        rows.append(dict(exp=e, band=bn, scope="all disks", **gap.to_dict(), slope_per_day=slope(gap.values), lo=lo, hi=hi, trend=v1))
        rows.append(dict(exp=e, band=bn, scope="same leaf", **diff.mean().to_dict(), slope_per_day=sl.mean(), p_slope=tt.pvalue, trend=v2,
                         **{f"p {t}": p_ for t, p_ in zip(T, pv)}))
pd.DataFrame(rows).to_csv(out / "band_gap_by_day.csv", index=False)

fig, axs = plt.subplots(2, 5, figsize=(21, 7.6))
for j, bn in enumerate(BANDS):
    for e in EXP:
        gap, se, diff, na, nb_ = RES[(e, bn)]
        axs[0, j].errorbar(TN, gap, se, color=ECOL[e], marker="o", lw=1.8, capsize=2, label=f"{e} ({na} vs {nb_} disks)")
        axs[1, j].errorbar(TN + (0.05 if e == "Exp5" else -0.05), diff.mean(), diff.sem(), color=ECOL[e], marker="o", lw=1.8, capsize=2, label=f"{e} ({len(diff)} leaves)")
    for i in (0, 1):
        ax = axs[i, j]; ax.axhline(0, color="#52514e", lw=0.6); ax.set_xticks(TN); ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{bn} nm · {'all disks' if i == 0 else 'same leaf'}", loc="left", fontweight="bold", fontsize=10)
        if j == 0: ax.set_ylabel("reflectance, no-spore minus sporulating"); ax.legend(fontsize=7.5, frameon=False)
    axs[1, j].set_xlabel("dpi")
fig.suptitle("No-spore minus sporulating reflectance at each scan day, by band (mean ± SE; top: all disks, bottom: inside the same leaf)" + NOTE, x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(out / "fig_band_gap_by_day.png", dpi=140); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
for ax, e in zip(axs, EXP):
    wlb, G = SPEC[e]
    for t in T:
        mu, se = G[t].mean().values, G[t].sem().values
        ax.plot(wlb, mu, color=TCOL[t], lw=1.6, label=t); ax.fill_between(wlb, mu - se, mu + se, color=TCOL[t], alpha=0.12, lw=0)
    for x in (550, 680, 720): ax.axvline(x, color="#52514e", ls=":", lw=0.6)
    ax.axhline(0, color="#52514e", lw=0.6); ax.set_xlabel("wavelength (nm)"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{e} · same leaf ({len(G[T[0]])} leaves)", loc="left", fontweight="bold", fontsize=10)
axs[0].set_ylabel("reflectance, no-spore minus sporulating"); axs[0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Whole spectrum: no-spore minus sporulating disks of the same leaf, one line per scan day (band ± SE; dotted 550, 680, 720 nm)" + NOTE.replace(" — ", "\n"), x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(out / "fig_gap_spectrum_by_day.png", dpi=140)

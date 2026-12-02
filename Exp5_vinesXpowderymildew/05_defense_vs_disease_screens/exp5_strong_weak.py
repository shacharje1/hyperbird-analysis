"""Exp5: (1) the three accession behaviours, (2) strong vs weak disease disks within each vine: day-to-day spectral change.

Disease class per DISK from Blackbird hyphae at 10 dpi: strong >= 50 %, weak < 25 %, 25-50 % left out (intermediate).
Day-to-day change = this scan minus the previous scan of the same disk: 0->1, 1->2, 2->3, 3->6 dpi (the last per day, /3).
Tests per vine x interval x index: mixed model  change ~ strong + (1|leaf); Wald p of the strong term; BH-FDR over all.
Figures
  three_behaviours.png           hyphae and spores at 10 dpi per isolate, accessions grouped by behaviour
  sw_daily_change_spectra.png    rows = vine, columns = interval: day-to-day change spectrum, strong vs weak (mean ± SE)
  sw_difference_spectra.png      strong minus weak of the day-to-day change, one line per interval, per vine
  sw_level_spectra.png           strong minus weak of the reflectance itself at each scan day (incl. 0 dpi), per vine
  sw_index_heatmap.png           strong - weak difference in daily index change (t-statistic), vine x interval x index
  sw_index_trajectories.png      index level over time, strong vs weak, per vine
Usage: exp5_strong_weak.py DISK_MEASURES.csv SPECTRA_MEAN.csv INDICES.csv OUTDIR [--strong 50 --weak 25 --by hyphae_10dpi]
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from design import TIMES

warnings.filterwarnings("ignore")
p = argparse.ArgumentParser()
p.add_argument("measures"); p.add_argument("spectra"); p.add_argument("indices"); p.add_argument("out")
p.add_argument("--strong", type=float, default=50); p.add_argument("--weak", type=float, default=25)
p.add_argument("--by", default="hyphae_10dpi")
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rep = open(out / "strong_weak_report.txt", "w")


def P(*x):
    s = " ".join(str(v) for v in x); print(s); rep.write(s + "\n")


ISO = ["258", "281", "287", "301", "300", "G19", "288"]  # ordered by mean hyphal growth on the resistant accessions
LIN = {"258": "IL", "281": "IL", "287": "IL", "288": "B", "300": "B", "301": "?", "G19": "NY"}
IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]
SC, WC = "#c0392b", "#2a78d6"
m = pd.read_csv(a.measures, dtype={"cond": str}).set_index("id")
acc = sorted(m.group.unique())

# ---------- 1. three behaviours
BEH = [("Fully susceptible:\nisolates differ only in sporulation", ["Chardonnay"]),
       ("Strong isolate-specific resistance:\n258 overcomes it, B isolates and G19 barely grow", ["Karadzhandal", "OlmoO35-11"]),
       ("Same isolate ranking, partial resistance\n(G19 on SochalKaraKash is the exception)", ["LateVavilov", "SochalKaraKash"])]
ACOL = {"Chardonnay": "#6b3fa0", "Karadzhandal": "#c0392b", "OlmoO35-11": "#e67e22", "LateVavilov": "#1baf7a", "SochalKaraKash": "#2a78d6"}
fig, axs = plt.subplots(2, 3, figsize=(13.5, 6.6), sharex=True, sharey="row")
for j, (title, gs) in enumerate(BEH):
    for i, (y, lab) in enumerate((("hyphae_10dpi", "hyphae at 10 dpi (% of patches)"), ("spores_10dpi", "spores at 10 dpi (% of patches)"))):
        ax = axs[i, j]
        for k, g in enumerate(gs):
            s = m[m.group == g].groupby("cond")[y].agg(["mean", "sem"]).reindex(ISO)
            x = np.arange(len(ISO)) + (k - (len(gs) - 1) / 2) * 0.36
            ax.bar(x, s["mean"], 0.36 if len(gs) > 1 else 0.6, yerr=s["sem"], color=ACOL[g], label=g, capsize=2, error_kw=dict(lw=0.8))
        ax.set_xticks(range(len(ISO))); ax.set_xticklabels([f"{i_}\n{LIN[i_]}" for i_ in ISO], fontsize=8)
        ax.set_ylim(0, 100); ax.grid(axis="y", lw=0.3, alpha=0.5); ax.set_axisbelow(True)
        if i == 0:
            ax.set_title(title, fontsize=9.5); ax.legend(fontsize=8, frameon=True, framealpha=0.92, edgecolor="none", loc="upper right")
        if j == 0:
            ax.set_ylabel(lab, fontsize=9)
        if i == 1:
            ax.set_xlabel("isolate (ordered from most to least aggressive on the resistant accessions)", fontsize=8)
fig.suptitle("Exp5 – three behaviours of the accessions towards the seven isolates (Blackbird, mean ± SE over disks)", fontsize=11)
fig.tight_layout(); fig.savefig(out / "three_behaviours.png", dpi=150); plt.close(fig)

# ---------- 2. strong vs weak
m["cls"] = np.where(m[a.by] >= a.strong, "strong", np.where(m[a.by] < a.weak, "weak", "mid"))
P(f"Disease class per disk from {a.by}: strong >= {a.strong:g} %, weak < {a.weak:g} %, in between left out")
P(pd.crosstab(m.group, m.cls).to_string())
P("\nIsolates behind each class (disks):"); P(pd.crosstab([m.group, m.cls], m.cond).to_string())
both = m[m.cls != "mid"].groupby(["group", "leaf"]).cls.nunique()
P("\nLeaves that carry BOTH strong and weak disks (class set by isolate, not by leaf):", both[both == 2].groupby("group").size().to_dict(),
  " of leaves:", m.groupby("group").leaf.nunique().to_dict())

d = pd.read_csv(a.indices, dtype={"cond": str})
d = d[d.id.isin(m.index)].copy()
d["cls"] = m.cls.reindex(d.id).values; d["leaf"] = m.leaf.reindex(d.id).values
sp = pd.read_csv(a.spectra)
wl = sp.columns[5:].astype(float).values
S = d[["folder", "name", "id", "group", "cls", "leaf", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
tnum = {t: float(t.split()[0]) for t in TIMES}
INT = [(TIMES[k], TIMES[k + 1]) for k in range(len(TIMES) - 1)]
ilab = lambda t0, t1: f"{t0.split()[0]}→{t1}" + (" (per day)" if tnum[t1] - tnum[t0] > 1 else "")


def at(tp):
    x = S[S.dpi == tp].set_index("id")
    return x[["group", "cls", "leaf"]], x.iloc[:, 6:]


def daily(t0, t1):
    m0, x0 = at(t0); m1, x1 = at(t1); ids = x1.index.intersection(x0.index)
    return m1.loc[ids], (x1.loc[ids].values.astype(float) - x0.loc[ids].values.astype(float)) / (tnum[t1] - tnum[t0])


def ms(A):
    return A.mean(0), A.std(0, ddof=1) / np.sqrt(len(A)) if len(A) > 1 else np.zeros(A.shape[1])


vines = acc
fig, axs = plt.subplots(len(vines), len(INT), figsize=(3.6 * len(INT), 2.2 * len(vines)), sharex=True, sharey=True)
fig2, axs2 = plt.subplots(1, len(vines), figsize=(3.5 * len(vines), 3.4), sharey=True)
icol = ["#3b6fd1", "#22a884", "#e8a202", "#d1342f"]
for i, g in enumerate(vines):
    for j, (t0, t1) in enumerate(INT):
        mm, D = daily(t0, t1); ax = axs[i, j]; mu = {}
        for cls, col in (("strong", SC), ("weak", WC)):
            k = ((mm.group == g) & (mm.cls == cls)).values
            if k.sum() >= 3:
                mu[cls], se = ms(D[k]); ax.plot(wl, mu[cls], color=col, lw=1.2, label=f"{cls} (n={k.sum()})")
                ax.fill_between(wl, mu[cls] - se, mu[cls] + se, color=col, alpha=0.18, lw=0)
        ax.axhline(0, color="k", lw=0.5); ax.tick_params(labelsize=7); ax.legend(fontsize=6.5, frameon=False, loc="lower left")
        if i == 0:
            ax.set_title(ilab(t0, t1), fontsize=10)
        if j == 0:
            ax.set_ylabel(g, fontsize=9)
        if i == len(vines) - 1:
            ax.set_xlabel("wavelength (nm)", fontsize=8)
        if len(mu) == 2:
            axs2[i].plot(wl, mu["strong"] - mu["weak"], color=icol[j], lw=1.3, label=ilab(t0, t1))
    axs2[i].axhline(0, color="k", lw=0.5); axs2[i].set_title(g, fontsize=10); axs2[i].set_xlabel("wavelength (nm)")
    for v in (550, 680, 720):
        axs2[i].axvline(v, color="#bbb", lw=0.4, ls=":")
fig.suptitle("Exp5 – day-to-day change in reflectance, strong-disease vs weak-disease disks of the same vine (mean ± SE)", fontsize=11)
fig.supylabel("change in reflectance per day", fontsize=9)
fig.tight_layout(rect=(0.01, 0, 1, 0.98)); fig.savefig(out / "sw_daily_change_spectra.png", dpi=140); plt.close(fig)
axs2[0].set_ylabel("strong − weak:\ndaily change in reflectance"); axs2[1].legend(fontsize=7, frameon=False)
fig2.suptitle("Exp5 – how the day-to-day spectral change of strong-disease disks differs from weak-disease disks (dotted: 550, 680, 720 nm)", fontsize=10)
fig2.tight_layout(); fig2.savefig(out / "sw_difference_spectra.png", dpi=140); plt.close(fig2)

# level difference at each scan day (shows what is already there at 0 dpi)
fig, axs = plt.subplots(1, len(vines), figsize=(3.5 * len(vines), 3.4), sharey=True)
tcol = dict(zip(TIMES, ["#222222", "#3b6fd1", "#22a884", "#e8a202", "#d1342f"]))
for ax, g in zip(axs, vines):
    for tp in TIMES:
        mm, x = at(tp); ks, kw = ((mm.group == g) & (mm.cls == "strong")).values, ((mm.group == g) & (mm.cls == "weak")).values
        if ks.sum() >= 3 and kw.sum() >= 3:
            ax.plot(wl, x.values[ks].astype(float).mean(0) - x.values[kw].astype(float).mean(0), color=tcol[tp], lw=1.3, label=tp)
    ax.axhline(0, color="k", lw=0.5); ax.set_title(g, fontsize=10); ax.set_xlabel("wavelength (nm)")
axs[0].set_ylabel("strong − weak: reflectance"); axs[1].legend(fontsize=7, frameon=False)
fig.suptitle("Exp5 – reflectance of strong-disease minus weak-disease disks at each scan day (0 dpi = before any infection)", fontsize=10)
fig.tight_layout(); fig.savefig(out / "sw_level_spectra.png", dpi=140); plt.close(fig)

# ---------- indices
w = d.pivot_table(index="id", columns="dpi", values=IDX)
rows = []
for ix in IDX:
    for (t0, t1) in INT + [(TIMES[0], TIMES[0])]:
        if t0 == t1:
            val = w[(ix, t0)]; name = f"level at {t0}"
        else:
            val = (w[(ix, t1)] - w[(ix, t0)]) / (tnum[t1] - tnum[t0]); name = ilab(t0, t1)
        f = m[["group", "cls", "leaf"]].join(val.rename("y")).dropna()
        f = f[f.cls != "mid"]
        for g in vines + ["all resistant vines"]:
            s = f[f.group == g] if g in vines else f[f.group != "Chardonnay"]
            if s.cls.nunique() < 2 or s.groupby("cls").size().min() < 3:
                continue
            s = s.assign(strong=(s.cls == "strong").astype(int))
            try:
                fm = "y ~ strong" + (" + C(group)" if g not in vines else "")
                r = smf.mixedlm(fm, s, groups=s.leaf).fit(reml=False); est, t_, pv = r.params["strong"], r.tvalues["strong"], r.pvalues["strong"]
            except Exception:
                est, t_, pv = np.nan, np.nan, np.nan
            rows.append(dict(index=ix, interval=name, vine=g, n_strong=int(s.strong.sum()), n_weak=int((1 - s.strong).sum()),
                             mean_strong=s.y[s.strong == 1].mean(), mean_weak=s.y[s.strong == 0].mean(), strong_minus_weak=est, t=t_, p=pv))
R = pd.DataFrame(rows); ok = R.p.notna(); R.loc[ok, "q"] = multipletests(R.p[ok], method="fdr_bh")[1]
R.to_csv(out / "sw_index_tests.csv", index=False)
P(f"\nIndex tests (change ~ strong + (1|leaf)): {int((R.q < 0.05).sum())} of {int(ok.sum())} at q<0.05")
P(R[R.q < 0.05].sort_values("p").round(4).to_string(index=False))
cols = [ilab(*x) for x in INT]
fig, axs = plt.subplots(1, len(IDX), figsize=(1.95 * len(IDX), 3.3), sharey=True)
vv = [v for v in vines + ["all resistant vines"] if v in R.vine.unique()]
for ax, ix in zip(axs, IDX):
    r = R[R["index"] == ix]
    Z = r.pivot(index="vine", columns="interval", values="t").reindex(index=vv, columns=[f"level at {TIMES[0]}"] + cols)
    Q = r.pivot(index="vine", columns="interval", values="q").reindex(index=vv, columns=Z.columns)
    im = ax.imshow(Z.values, cmap="RdBu_r", vmin=-5, vmax=5, aspect="auto")
    for i_ in range(Z.shape[0]):
        for j_ in range(Z.shape[1]):
            if Q.values[i_, j_] < 0.05:
                ax.text(j_, i_, "*", ha="center", va="center", fontsize=11)
    ax.axvline(0.5, color="k", lw=1); ax.set_title(ix, fontsize=9)
    ax.set_xticks(range(Z.shape[1])); ax.set_xticklabels(["0 dpi\nlevel"] + [c.replace(" (per day)", "").replace(" dpi", "") for c in cols], fontsize=6.5)
axs[0].set_yticks(range(len(vv))); axs[0].set_yticklabels(vv, fontsize=8)
fig.colorbar(im, ax=axs, fraction=0.012, pad=0.01, label="strong − weak (t)")
fig.suptitle("Exp5 – strong vs weak disease: index before infection (first column) and its day-to-day change (* q<0.05; red = higher in strong)", fontsize=10, x=0.45)
fig.savefig(out / "sw_index_heatmap.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# trajectories
rv = [v for v in vines if (m[m.group == v].cls == "weak").sum() >= 3]
fig, axs = plt.subplots(len(rv), len(IDX), figsize=(2.0 * len(IDX), 1.9 * len(rv)), sharex=True)
tt = [tnum[t] for t in TIMES]
for i, g in enumerate(rv):
    for j, ix in enumerate(IDX):
        ax = axs[i, j]
        for cls, col in (("strong", SC), ("weak", WC)):
            ids = m.index[(m.group == g) & (m.cls == cls)]
            x = w[ix].reindex(ids)[TIMES]; x = x - x[TIMES[0]].values[:, None]
            ax.errorbar(tt, x.mean(), x.sem(), color=col, marker="o", ms=2.5, lw=1.2, capsize=1.5, label=cls)
        ax.axhline(0, color="k", lw=0.4); ax.tick_params(labelsize=6.5)
        if i == 0:
            ax.set_title(ix, fontsize=9)
        if j == 0:
            ax.set_ylabel(g, fontsize=8)
        if i == len(rv) - 1:
            ax.set_xlabel("dpi", fontsize=8)
axs[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Exp5 – index change from 0 dpi, strong-disease (red) vs weak-disease (blue) disks of the same vine (mean ± SE)", fontsize=10)
fig.tight_layout(); fig.savefig(out / "sw_index_trajectories.png", dpi=140); plt.close(fig)
rep.close()

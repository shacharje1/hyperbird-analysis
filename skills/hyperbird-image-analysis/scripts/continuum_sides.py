"""Treat the main axes as a continuum: which disks are firmly on either side of the middle, and what changes with time.

Axes: PCA fitted on all time points pooled, excluded line (default Thompson Seedless) left out, then projected in.
Each axis is oriented so the excluded line sits on the + side ("TS side"): orientation only, no assumption about it.
Position of a disk on a day = its score minus that day's median score of the panel (removes shifts shared by all
disks on that day).
1. Sides: mean position over the early window (default 0.5-3 dpi) per disk; z = mean / (pooled within-disk
   day-to-day SD / sqrt(n days)); p two-sided; BH-FDR over disks. firm (q<0.05) on the TS side / other side, else
   "too close to call". The same is repeated for the late window (6-10 dpi) to see who crosses.
2. Fan-out: SD of the disks' positions at each time point, with a bootstrap 95% CI (resampling disks).
3. Trends: per disk Kendall tau of position vs time over all time points (Theil-Sen slope), BH-FDR.
Usage: continuum_sides.py SPECTRA.csv INDICES.csv OUTDIR [--exclude ThompsonSeedless] [--early 0.5,3] [--late 6,10]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, kendalltau, theilslopes
from sklearn.decomposition import PCA

IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    q = p[o] * m / np.arange(1, m + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    r = np.empty(m); r[o] = np.clip(q, 0, 1); return r


def analyse(name, F, disk, t, is_x, times, a, out, axis=0):
    mu = F[~is_x].mean(0)
    p = PCA(axis + 1).fit(F[~is_x] - mu); sc = p.transform(F - mu)[:, axis]
    if is_x.any() and sc[is_x].mean() < 0:
        sc = -sc
    df = pd.DataFrame(dict(disk=disk, t=t, score=sc, x=is_x))
    med = df[~df.x].groupby("t").score.median()
    df["pos"] = df.score - df.t.map(med)
    e0, e1 = a.early; l0, l1 = a.late
    W = df[~df.x].pivot_table(index="disk", columns="t", values="pos")
    def side(lo, hi, frame):
        cols = [c for c in frame.columns if lo <= c <= hi]
        sub = frame[cols]
        resid = sub.sub(sub.mean(1), axis=0)
        n_ = sub.notna().sum(1)
        pooled_sd = np.sqrt((resid ** 2).sum().sum() / max((n_ - 1).clip(lower=0).sum(), 1))
        m = sub.mean(1); se = pooled_sd / np.sqrt(n_)
        z = m / se; pv = 2 * norm.sf(np.abs(z))
        ok = n_ >= 2
        q = pd.Series(np.nan, index=sub.index); q[ok] = bh(pv[ok])
        cls = np.where(~ok, "insufficient data", np.where(q < 0.05, np.where(m > 0, "TS side (firm)", "other side (firm)"), "too close to call"))
        return pd.DataFrame(dict(mean_pos=m.round(3), se=se.round(3), z=z.round(2), q=q.round(4), n_days=n_, side=cls)), pooled_sd
    E, sd_e = side(e0, e1, W); L, sd_l = side(l0, l1, W)
    # excluded line: same calculation against the same pooled SD
    X = df[df.x].pivot_table(index="disk", columns="t", values="pos")
    xr = []
    for d in X.index:
        for lab, (lo, hi), sd_ in (("early", a.early, sd_e), ("late", a.late, sd_l)):
            v = X.loc[d, [c for c in X.columns if lo <= c <= hi]].dropna()
            if len(v):
                z = v.mean() / (sd_ / np.sqrt(len(v)))
                pct = 100 * np.mean(W[[c for c in W.columns if lo <= c <= hi]].mean(1).dropna() < v.mean())
                xr.append(dict(disk=d, window=lab, mean_pos=round(v.mean(), 3), z=round(z, 2), percentile=round(pct)))
    XR = pd.DataFrame(xr)
    # trends
    tr = []
    for d, row in W.iterrows():
        v = row.dropna()
        if len(v) >= 4:
            tau, pv = kendalltau(v.index, v.values); sl = theilslopes(v.values, v.index)[0]
            tr.append(dict(disk=d, n=len(v), tau=round(tau, 2), slope_per_day=round(sl, 4), p=pv))
    T = pd.DataFrame(tr); T["q"] = bh(T.p).round(4); T["p"] = T.p.round(4)
    T["trend"] = np.where(T.q < 0.1, np.where(T.slope_per_day > 0, "toward TS side", "away from TS side"), "")
    # fan-out
    rng = np.random.default_rng(0); fan = []
    for tt in times:
        v = W[tt].dropna().to_numpy()
        bs = [np.std(rng.choice(v, len(v))) for _ in range(2000)]
        fan.append(dict(dpi=tt, n=len(v), sd=round(np.std(v), 3), lo=round(np.percentile(bs, 2.5), 3), hi=round(np.percentile(bs, 97.5), 3)))
    FAN = pd.DataFrame(fan)
    tab = E.add_prefix("early_").join(L.add_prefix("late_"), how="outer").join(T.set_index("disk")[["tau", "slope_per_day", "p", "q", "trend"]], how="left")
    tab.index = [i.replace("sKarad_", "") for i in tab.index]
    tab = tab.sort_values("early_mean_pos", ascending=False)
    tag = name.replace(" ", "_").replace("(", "").replace(")", "")
    tab.to_csv(out / f"sides_{tag}_axis{axis + 1}.csv"); FAN.to_csv(out / f"fanout_{tag}_axis{axis + 1}.csv", index=False)

    # figure
    fig, axs = plt.subplots(1, 3, figsize=(17, 0.2 * len(tab) + 3), gridspec_kw=dict(width_ratios=[1.3, 1.4, 0.9]))
    col = {"TS side (firm)": "#e8417f", "other side (firm)": "#2a78d6", "too close to call": "0.6", "insufficient data": "0.85"}
    y = np.arange(len(tab))[::-1]
    axs[0].errorbar(tab.early_mean_pos, y, xerr=1.96 * tab.early_se, fmt="none", ecolor="0.7", lw=1)
    axs[0].scatter(tab.early_mean_pos, y, c=[col[s] for s in tab.early_side], s=26, zorder=3)
    for _, r in XR[XR.window == "early"].iterrows():
        axs[0].axvline(r.mean_pos, color="k", ls="--", lw=1)
        axs[0].text(r.mean_pos, len(tab) + .3, r.disk.replace("ThompsonSeedless", "TS"), rotation=90, fontsize=6, ha="center", va="bottom")
    axs[0].axvline(0, color="k", lw=1)
    axs[0].set_yticks(y, [f"{i}{'  *' if isinstance(tr_, str) and tr_ else ''}" for i, tr_ in zip(tab.index, tab.trend)], fontsize=6.5)
    axs[0].set_xlabel(f"mean position {e0:g}-{e1:g} dpi (± 95% CI); + = TS side")
    axs[0].set_title(f"{name}, axis {axis + 1}: which side, firmly?\npink/blue = firm (FDR<5%), grey = too close to call; * = trend over time", fontsize=8)
    for d, row in W.iterrows():
        dn = d.replace("sKarad_", "")
        s_ = tab.loc[dn, "early_side"] if dn in tab.index else "insufficient data"
        v = row.dropna(); axs[1].plot(v.index, v.values, color=col[s_], alpha=.55, lw=1)
    for d in X.index:
        v = X.loc[d].dropna(); axs[1].plot(v.index, v.values, color="k", ls="--", lw=1.8, marker="D", ms=4, label=d.replace("ThompsonSeedless", "TS"))
    axs[1].axhline(0, color="k", lw=.6); axs[1].set_xlabel("dpi"); axs[1].set_ylabel("position (relative to that day's panel median)")
    axs[1].set_title("position over time, coloured by early side", fontsize=8); axs[1].legend(fontsize=7)
    axs[2].errorbar(FAN.dpi, FAN.sd, yerr=[FAN.sd - FAN.lo, FAN.hi - FAN.sd], marker="o", capsize=3)
    axs[2].set_xlabel("dpi"); axs[2].set_ylabel("spread of positions (SD)"); axs[2].set_title("do the disks fan out over time?", fontsize=8)
    fig.tight_layout(); fig.savefig(out / f"sides_{tag}_axis{axis + 1}.png", dpi=130); plt.close(fig)
    return tab, FAN, XR, p.explained_variance_ratio_[axis], sd_e


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    a.early = [float(x) for x in a.early.split(",")]; a.late = [float(x) for x in a.late.split(",")]
    ind = pd.read_csv(a.indices)
    sp = pd.read_csv(a.spectra).merge(ind[["folder", "name", "dpi"]], on=["folder", "name"])
    wcols = [c for c in sp.columns if c.replace(".", "", 1).isdigit()]
    wl = np.array(wcols, float); sel = (wl >= 420) & (wl <= a.wl_max)
    X = sp[wcols].to_numpy(float)[:, sel]; b = np.digitize(wl[sel], np.arange(420, a.wl_max + 10, 10)) - 1
    Xb = np.stack([X[:, b == k].mean(1) for k in np.unique(b)], 1)
    Xs = (Xb - Xb.mean(1, keepdims=True)) / Xb.std(1, keepdims=True)
    for df in (sp, ind):
        df["disk"] = df["name"].str.split("_", n=1).str[1]
        df["t"] = df["dpi"].str.extract(r"([\d.]+)")[0].astype(float)
        df["x"] = df.disk.str.contains(a.exclude)
    times = sorted(sp.t.unique())
    I = ind[IDX].to_numpy(float); m_ = ~ind.x.to_numpy(); Iz = (I - I[m_].mean(0)) / I[m_].std(0)
    pd.set_option("display.width", 240); pd.set_option("display.max_rows", 80)
    for name, F, df in (("spectral shape", Xs, sp), ("indices", Iz, ind)):
        for ax in range(a.n_axes):
            tab, FAN, XR, ev, sd = analyse(name, F, df.disk.to_numpy(), df.t.to_numpy(), df.x.to_numpy(), times, a, out, ax)
            print(f"\n===== {name}, axis {ax + 1} ({ev * 100:.0f}% of variation); pooled day-to-day SD {sd:.3f}")
            print("early sides:", tab.early_side.value_counts().to_dict(), " | late sides:", tab.late_side.value_counts().to_dict())
            print("excluded line:", XR.to_dict("records"))
            print("fan-out SD by dpi:", dict(zip(FAN.dpi, FAN.sd)), " CI:", dict(zip(FAN.dpi, zip(FAN.lo, FAN.hi))))
            print("trends (q<0.1):", tab[tab.trend != ""][["tau", "slope_per_day", "q", "trend"]].to_dict("index") if (tab.trend != "").any() else "none")
            print(tab[["early_mean_pos", "early_z", "early_q", "early_side", "late_mean_pos", "late_side", "tau", "q"]].to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spectra"); p.add_argument("indices"); p.add_argument("outdir")
    p.add_argument("--exclude", default="ThompsonSeedless"); p.add_argument("--wl-max", type=float, default=750)
    p.add_argument("--early", default="0.5,3"); p.add_argument("--late", default="6,10"); p.add_argument("--n-axes", type=int, default=2)
    main(p.parse_args())

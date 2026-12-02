"""Diseased vs defended average change spectra, per split (hyphae / spores at 10 dpi) and inside each vine, Exp4 vs Exp5.

Class (same criteria as before): disease >= 50 %, defense < 25 % of the split's BlackBird measure at 10 dpi. Unpaired: every
disk of the group counts. Spectra: each experiment's pipeline pixel route (raw cubes), binned to 5 bands.
  fig_<split>_pooled.png    diseased minus defended change spectrum, all vines pooled and resistant vines only (95 % CI)
  fig_<split>_by_vine.png   same, inside each vine (rows) for 0->1, 0->3, 0->6, 3->6 dpi; blank where a class has < 3 disks
  fig_band_summary.png      z of the diseased-minus-defended change in four bands, every vine x interval, both splits
  band_summary.csv          the numbers behind fig_band_summary (difference, z, n per class)
Usage: exp45_vine_spectra.py OUT
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

SA = Path("/path/to/analysis")
EXP = {"Exp4": SA / "Exp4_analysis/exp4_pipeline/results", "Exp5": SA / ("Exp5_analysis/exp5_pipeline/" + os.environ.get("EXP5_RESULTS", "results"))}
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}
SPLITS = {"hyphae_10dpi": "Hyphae split", "spores_10dpi": "Spore split"}
VINES = ["Chardonnay", "Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash"]
TIMES = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]
INTS = [("0 dpi", "1 dpi"), ("0 dpi", "3 dpi"), ("0 dpi", "6 dpi"), ("3 dpi", "6 dpi")]
BANDS = {"blue 450–490": (450, 490), "green 545–555": (545, 555), "red 660–680": (660, 680), "NIR 760–880": (760, 880)}
MIN_N = 3
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def load(root):
    m = pd.read_csv(root / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    d = pd.read_csv(root / "pixel/indices.csv", dtype={"cond": str})
    d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(root / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    BW = 5; nb = len(wl) // BW * BW; wlb = wl[:nb].reshape(-1, BW).mean(1)
    X = {t: pd.DataFrame(S[S.dpi == t].iloc[:, 4:].values.astype(float)[:, :nb].reshape(-1, nb // BW, BW).mean(2),
                         index=S[S.dpi == t].id.values) for t in TIMES}
    return m, X, wlb


D = {e: load(r) for e, r in EXP.items()}


def diff(m, X, by, sel, t0, t1):
    """diseased - defended change spectrum among disks `sel`; returns mean, se, n_dis, n_def (None if a class < MIN_N)."""
    cls = np.where(m[by] >= 50, "disease", np.where(m[by] < 25, "defense", "mid"))
    c = X[t1].index.intersection(X[t0].index)
    A = X[t1].loc[c] - X[t0].loc[c]
    ids = m.index[sel]
    a = A.loc[A.index.intersection(ids[cls[sel] == "disease"])]; b = A.loc[A.index.intersection(ids[cls[sel] == "defense"])]
    if len(a) < MIN_N or len(b) < MIN_N:
        return None, None, len(a), len(b)
    return (a.mean() - b.mean()).values, np.sqrt(a.sem() ** 2 + b.sem() ** 2).values, len(a), len(b)


rows = []


def draw(ax, by, selector, t0, t1, tag):
    txt = []
    for e, (m, X, wl) in D.items():
        mu, se, na, nd = diff(m, X, by, selector(m), t0, t1)
        txt.append(f"{e}: {na} vs {nd}")
        rec = dict(split=by, group=tag, exp=e, interval=f"{t0.split()[0]}→{t1.split()[0]}", n_disease=na, n_defense=nd)
        if mu is None:
            rows.append(rec); continue
        ax.plot(wl, mu, color=ECOL[e], lw=1.6); ax.fill_between(wl, mu - 1.96 * se, mu + 1.96 * se, color=ECOL[e], alpha=0.15, lw=0)
        for k, (lo, hi) in BANDS.items():
            s = (wl >= lo) & (wl <= hi); rec[f"{k} diff"] = mu[s].mean(); rec[f"{k} z"] = mu[s].mean() / se[s].mean()
        rows.append(rec)
    ax.axhline(0, color=INK2, lw=0.7)
    for v in (550, 680, 720): ax.axvline(v, color=GRID, lw=1, zorder=0)
    ax.text(0.99, 0.03, "diseased vs defended\n" + "\n".join(txt), transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color=INK2)


for by, lab in SPLITS.items():
    # pooled
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.2), sharex=True)
    for r_, (tag, selector) in enumerate((("all vines", lambda m: np.ones(len(m), bool)), ("resistant vines", lambda m: (m.group != "Chardonnay").values))):
        for c_, (t0, t1) in enumerate(INTS):
            ax = axs[r_, c_]; draw(ax, by, selector, t0, t1, tag)
            ax.set_title(f"{tag} · {t0.split()[0]}→{t1}", loc="left")
            if c_ == 0: ax.set_ylabel("diseased − defended\nchange in reflectance")
            if r_ == 1: ax.set_xlabel("wavelength (nm)")
    fig.legend([plt.Line2D([], [], color=ECOL[e], lw=2) for e in EXP], list(EXP), loc="upper right", ncol=2, bbox_to_anchor=(0.995, 0.955))
    fig.suptitle(f"{lab}: all diseased minus all defended disks (95 % CI), Exp4 vs Exp5", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out / f"fig_{by.split('_')[0]}_pooled.png", dpi=150); plt.close(fig)

    # by vine
    fig, axs = plt.subplots(len(VINES), 4, figsize=(15, 14), sharex=True)
    for r_, v in enumerate(VINES):
        ylims = []
        for c_, (t0, t1) in enumerate(INTS):
            ax = axs[r_, c_]; draw(ax, by, lambda m, v=v: (m.group == v).values, t0, t1, v)
            ax.set_title(f"{v} · {t0.split()[0]}→{t1}", loc="left", fontsize=9.5)
            if c_ == 0: ax.set_ylabel("diseased − defended")
            if r_ == len(VINES) - 1: ax.set_xlabel("wavelength (nm)")
    fig.legend([plt.Line2D([], [], color=ECOL[e], lw=2) for e in EXP], list(EXP), loc="upper right", ncol=2, bbox_to_anchor=(0.995, 0.985))
    fig.suptitle(f"{lab}, inside each vine: diseased minus defended change spectrum (95 % CI). Empty panel = fewer than {MIN_N} disks in a class",
                 x=0.01, y=0.995, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(out / f"fig_{by.split('_')[0]}_by_vine.png", dpi=140); plt.close(fig)

R = pd.DataFrame(rows).drop_duplicates(["split", "group", "exp", "interval"])
R.to_csv(out / "band_summary.csv", index=False)

# ---------- band summary heat map
cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
GR = ["all vines", "resistant vines"] + VINES
fig, axs = plt.subplots(1, 2, figsize=(15, 11), sharey=True)
for ax, (by, lab) in zip(axs, SPLITS.items()):
    cols = [(e, f"{t0.split()[0]}→{t1.split()[0]}") for e in EXP for t0, t1 in INTS]
    rlab = [(g, b) for g in GR for b in BANDS]
    Z = np.full((len(rlab), len(cols)), np.nan)
    for i, (g, b) in enumerate(rlab):
        for j, (e, iv) in enumerate(cols):
            r = R[(R.split == by) & (R.group == g) & (R.exp == e) & (R.interval == iv)]
            if len(r) and f"{b} z" in r and pd.notna(r[f"{b} z"].iloc[0]):
                Z[i, j] = r[f"{b} z"].iloc[0]
    im = ax.imshow(np.clip(Z, -6, 6), cmap=cmap, vmin=-6, vmax=6, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, "–" if np.isnan(Z[i, j]) else f"{Z[i, j]:+.1f}", ha="center", va="center", fontsize=7,
                    color=INK2 if np.isnan(Z[i, j]) or abs(Z[i, j]) < 4 else SURF)
    for i in range(len(BANDS), len(rlab), len(BANDS)): ax.axhline(i - 0.5, color=SURF, lw=3)
    ax.axvline(len(INTS) - 0.5, color=SURF, lw=5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([iv for e, iv in cols], fontsize=8)
    ax.set_yticks(range(len(rlab))); ax.set_yticklabels([f"{g} · {b}" if b.startswith("blue") else b for g, b in rlab], fontsize=7.5)
    ax.set_title(lab, loc="left", pad=34); ax.tick_params(length=0)
    ax.text(1.5, -1.3, "Exp4", ha="center", fontsize=9, fontweight="bold", color=ECOL["Exp4"]); ax.text(5.5, -1.3, "Exp5", ha="center", fontsize=9, fontweight="bold", color=ECOL["Exp5"])
    for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=axs, shrink=0.5, pad=0.02); cb.set_label("z of diseased − defended change (orange: diseased rose more / fell less)"); cb.outline.set_visible(False)
fig.suptitle("Band by band, every group: |z| > 2 is roughly p < 0.05. '–' = fewer than 3 disks in a class",
             x=0.01, y=0.99, ha="left", fontsize=11, fontweight="bold")
fig.savefig(out / "fig_band_summary.png", dpi=150, bbox_inches="tight"); plt.close(fig)

pd.set_option("display.width", 250)
show = R[["split", "group", "exp", "interval", "n_disease", "n_defense", "green 545–555 z", "red 660–680 z", "NIR 760–880 z"]].round(1)
print(show.to_string(index=False))

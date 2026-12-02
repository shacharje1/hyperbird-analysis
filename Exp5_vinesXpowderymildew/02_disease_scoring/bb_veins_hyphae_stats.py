"""Summary of bb_veins_hyphae_run.py: do hyphae concentrate on / near veins, and do they run along them? Exp5, 3-5 dpi.

Groups per image: 'colonised' = BlackBird hyphae that day >= 20 % and detected hyphae > 1 per 1000 px;
'clean' = BlackBird hyphae that day < 2 % (anything detected there is glare, hairs, debris: the artefact baseline).
Relative density = zone density / the image's overall hyphae density (1 = no preference).
Orientation: mean |hypha - nearest vein| angle (0 along, 90 across; 45 = random) for hyphae within 36 um of a vein,
vs the same hyphae with the vein angles shuffled (null) and vs hyphae in the areole interior (> 72 um).
Dominant direction: doubled-angle mean of all hyphae vs of all veins in an image.
Usage: bb_veins_hyphae_stats.py BB_VEINS_DIR BLACKBIRD_LONG.csv OUTDIR
"""
import sys, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

src, bbl, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"colonised": "#eb6834", "clean": "#8a8984"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
ZONES = ["on", "d0_12", "d12_36", "d36_72", "far"]; ZLAB = ["on vein", "0–12 µm", "12–36 µm", "36–72 µm", "> 72 µm"]

rows = []
for f in src.glob("*.json"):
    r = json.load(open(f))
    if not r: continue
    d, name = f.stem.split("__"); r.update(dpi=int(d.replace("dpi", "")), name=name, id=int(name.split("-")[0]))
    rows.append(r)
D = pd.DataFrame(rows)
B = pd.read_csv(bbl); B = B[B.kind == "hyphae"][["id", "dpi", "pct", "group"]].drop_duplicates(["id", "dpi"])
D = D.merge(B, on=["id", "dpi"], how="left")
D["grp"] = np.where((D.pct >= 20) & (D.hy_frac > 1), "colonised", np.where(D.pct < 2, "clean", "other"))


def dom(h):
    h = np.asarray(h, float); th = np.radians(np.arange(5, 180, 10)) * 2
    c, s = (h * np.cos(th)).sum(), (h * np.sin(th)).sum()
    return np.degrees(np.arctan2(s, c)) / 2 % 180, np.hypot(c, s) / max(h.sum(), 1)


D[["hy_dir", "hy_aniso"]] = D.hy_angle_hist.apply(lambda h: pd.Series(dom(h)))
D[["vein_dir", "vein_aniso"]] = D.vein_angle_hist.apply(lambda h: pd.Series(dom(h)))
dd = np.abs(D.hy_dir - D.vein_dir) % 180; D["dir_diff"] = np.minimum(dd, 180 - dd)
for z in ZONES: D[f"rel_{z}"] = D[f"dens_{z}"] / D.hy_frac
D.drop(columns=["hy_angle_hist", "vein_angle_hist"]).to_csv(out / "per_image.csv", index=False)

res = []
print(D.groupby(["dpi", "grp"]).size().unstack())
for dpi in sorted(D.dpi.unique()):
    for g in ("colonised", "clean"):
        x = D[(D.dpi == dpi) & (D.grp == g)]
        rec = dict(dpi=dpi, group=g, n=len(x))
        for z in ZONES: rec[f"rel_{z}"] = x[f"rel_{z}"].median()
        lr = np.log(x.dens_on / x.dens_far).replace([np.inf, -np.inf], np.nan).dropna()
        rec["on_vs_far_ratio_median"] = float(np.exp(lr.median())) if len(lr) else np.nan
        rec["on_vs_far_p"] = stats.wilcoxon(lr).pvalue if len(lr) > 5 else np.nan
        o = x.dropna(subset=["mean_dang", "mean_dang_null"])
        rec["mean_dang"], rec["mean_dang_null"] = o.mean_dang.mean(), o.mean_dang_null.mean()
        rec["dang_minus_null"] = (o.mean_dang - o.mean_dang_null).mean()
        rec["dang_p"] = stats.wilcoxon(o.mean_dang - o.mean_dang_null).pvalue if len(o) > 5 else np.nan
        rec["frac_par"], rec["frac_par_null"] = o.frac_par.mean(), o.frac_par_null.mean()
        of = o.dropna(subset=["mean_dang_far"]); rec["mean_dang_far"] = of.mean_dang_far.mean()
        rec["near_minus_far_p"] = stats.wilcoxon(of.mean_dang - of.mean_dang_far).pvalue if len(of) > 5 else np.nan
        s = x[x.hy_aniso > 0.1]; rec["n_aniso"] = len(s); rec["dir_diff_mean"] = s.dir_diff.mean()
        rec["dir_diff_p"] = stats.wilcoxon(s.dir_diff - 45).pvalue if len(s) > 5 else np.nan
        res.append(rec)
R = pd.DataFrame(res); R.to_csv(out / "summary.csv", index=False)
pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))
# colonised minus clean, relative density on vein, per day (Mann-Whitney)
for dpi in sorted(D.dpi.unique()):
    a = D[(D.dpi == dpi) & (D.grp == "colonised")].rel_on; b = D[(D.dpi == dpi) & (D.grp == "clean")].rel_on
    if len(a) > 3 and len(b) > 3: print(dpi, "rel_on colonised vs clean", round(a.median(), 2), round(b.median(), 2), stats.mannwhitneyu(a, b).pvalue)

# ---------- figure
days = sorted(D.dpi.unique())
fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.3, 1, 1]})
ax = axs[0]
for g, ls in (("colonised", "-"), ("clean", ":")):
    for k, dpi in enumerate(days):
        x = D[(D.dpi == dpi) & (D.grp == g)]
        if len(x) < 5: continue
        m = [x[f"rel_{z}"].median() for z in ZONES]
        ax.plot(range(5), m, ls=ls, marker="o", color=COL[g], alpha=0.45 + 0.25 * k, lw=1.6, label=f"{g}, {dpi} dpi (n={len(x)})")
ax.axhline(1, color=INK2, lw=0.7); ax.set_xticks(range(5)); ax.set_xticklabels(ZLAB)
ax.set_ylabel("hyphae density / disk average"); ax.set_xlabel("distance from nearest vein")
ax.set_title("A · Where the hyphae are, relative to veins", loc="left"); ax.legend(fontsize=7)
ax = axs[1]
o = D[D.grp == "colonised"].dropna(subset=["mean_dang", "mean_dang_null"])
for k, dpi in enumerate(days):
    x = o[o.dpi == dpi]
    ax.scatter(np.full(len(x), k - 0.15) + np.random.default_rng(k).uniform(-0.08, 0.08, len(x)), x.mean_dang, s=10, color=COL["colonised"], alpha=0.5)
    ax.scatter(np.full(len(x), k + 0.15) + np.random.default_rng(k + 9).uniform(-0.08, 0.08, len(x)), x.mean_dang_null, s=10, color=COL["clean"], alpha=0.5)
ax.axhline(45, color=INK2, lw=0.7, ls="--"); ax.text(len(days) - 0.5, 45.3, "random = 45°", fontsize=7.5, color=INK2, ha="right", va="bottom")
ax.set_xticks(range(len(days))); ax.set_xticklabels([f"{d} dpi" for d in days]); ax.set_ylim(25, 60)
ax.set_ylabel("mean angle hypha vs nearest vein (°)")
ax.set_title("B · Hyphae near veins: angle to the vein", loc="left")
ax.legend([plt.Line2D([], [], marker="o", ls="", color=COL["colonised"]), plt.Line2D([], [], marker="o", ls="", color=COL["clean"])],
          ["real", "vein angles shuffled (null)"], fontsize=7.5, loc="lower left")
ax = axs[2]
s = D[(D.grp == "colonised") & (D.hy_aniso > 0.1)]
ax.hist(s.dir_diff, bins=np.arange(0, 91, 10), color=COL["colonised"], alpha=0.8, edgecolor=SURF)
ax.set_xlabel("dominant hyphae direction − dominant vein direction (°)"); ax.set_ylabel("images")
ax.set_title(f"C · Whole disk: main directions (n={len(s)})", loc="left")
fig.suptitle("Do powdery mildew hyphae follow the veins? Exp5 BlackBird images, 3–5 dpi", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out / "fig_veins_hyphae.png", dpi=150); plt.close(fig)
print("ok")

"""Day by day view of exp45_genotype_screen.py: severity fixed = BlackBird hyphae % at 6 dpi; spectra / indices of every scan day.
  fig_days_spectra.png   rho of reflectance and of the spectrum slope with hyphae 6 dpi, mean of the 4 resistant genotypes x 2 exps,
                         one curve per day; rows = level / change from 0 dpi / adjusted for 0 dpi
  fig_days_indices.png   the most consistent indices: mean rho per day (heat map, number = genotypes x exps with that sign of 8)
  fig_days_lines.png     ρ per genotype and experiment over the days for six key features (level and adjusted)
  days_top.csv           top 15 features per day and version
Usage: exp45_genotype_screen_days.py SCREEN_DIR
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

d0 = Path(sys.argv[1])
S = pd.read_csv(d0 / "screen.csv"); C = pd.read_csv(d0 / "consistency.csv")
RES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash"]
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]
DCOL = {"0 dpi": "#8a8984", "1 dpi": "#2a78d6", "2 dpi": "#6250d6", "3 dpi": "#1baf7a", "6 dpi": "#eb6834"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
VER = [("level", "Level on that day"), ("change", "Change from 0 dpi"), ("adjusted", "Adjusted for the disk's 0 dpi value")]

# ---------- spectra
fig, axs = plt.subplots(3, 2, figsize=(15, 10.5), sharex=True, sharey=True)
for i, (ver, lab) in enumerate(VER):
    for j, (pre, kl) in enumerate((("R", "reflectance"), ("dR", "slope of the spectrum"))):
        ax = axs[i, j]
        for t in T:
            x = C[(C.version == ver) & (C.dpi == t) & C.feature.str.match(rf"^{pre}\d")]
            if not len(x): continue
            x = x.assign(wl=x.feature.str.replace(pre, "").astype(int)).sort_values("wl")
            ax.plot(x.wl, x.mean_rho, color=DCOL[t], lw=1.9, label=t)
            s = x.n_same_sign >= 7
            ax.scatter(x.wl[s], x.mean_rho[s], s=10, color=DCOL[t], zorder=3)
        ax.axhline(0, color=INK2, lw=0.7); ax.set_ylim(-0.6, 0.6); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_title(f"{lab} · {kl}", loc="left")
        if j == 0: ax.set_ylabel("mean ρ with hyphae at 6 dpi")
        if i == 2: ax.set_xlabel("wavelength (nm)")
axs[0, 1].legend(title="scan day", fontsize=8, title_fontsize=8, loc="lower left", ncol=5)
fig.suptitle("Every scan day vs severity at 6 dpi: mean ρ over 4 resistant genotypes × 2 experiments (dots: same sign in ≥ 7 of 8)",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(d0 / "fig_days_spectra.png", dpi=140); plt.close(fig)

# ---------- indices x day heat map, per version
cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
I = C[C.kind == "index"]
fig, axs = plt.subplots(1, 3, figsize=(16, 9))
rows_out = []
for ax, (ver, lab) in zip(axs, VER):
    tt = T if ver == "level" else T[1:]
    x = I[(I.version == ver)]
    # rank by the best |stouffer z| over days
    top = x.assign(a=x.stouffer_z.abs()).groupby("feature").a.max().sort_values(ascending=False).head(22).index.tolist()
    Z = np.array([[x[(x.feature == f) & (x.dpi == t)].mean_rho.mean() for t in tt] for f in top])
    N = np.array([[x[(x.feature == f) & (x.dpi == t)].n_same_sign.mean() for t in tt] for f in top])
    ax.imshow(Z, cmap=cmap, vmin=-0.6, vmax=0.6, aspect="auto")
    for a in range(Z.shape[0]):
        for b in range(Z.shape[1]):
            ax.text(b, a, f"{Z[a, b]:+.2f}\n{int(N[a, b])}/8", ha="center", va="center", fontsize=6.5,
                    color=SURF if abs(Z[a, b]) > 0.42 else INK2, fontweight="bold" if N[a, b] >= 7 else "normal")
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=8); ax.set_xticks(range(len(tt)))
    ax.set_xticklabels(tt if ver == "level" else [f"0→{t}" if ver == "change" else t for t in tt])
    ax.set_title(lab, loc="left"); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
fig.suptitle("Indices on each scan day vs hyphae at 6 dpi inside each genotype: mean ρ, and how many of the 8 genotype × experiment tests share its sign",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.text(0.01, 0.01, "Orange: higher on disks that become more diseased. Bold: same sign in ≥ 7 of 8. Rows: the 22 indices with the strongest combined evidence on any day.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(d0 / "fig_days_indices.png", dpi=140); plt.close(fig)

# ---------- lines per genotype for key features
KEY = [("level", "NIR" if "NIR" in set(S.feature) else "R825", "NIR band (R825), level"), ("level", "CIgreen", "CIgreen, level"),
       ("level", "dR715", "red-edge slope 715 nm, level"), ("adjusted", "dR555", "slope 555 nm, adjusted"),
       ("adjusted", "a*", "a*, adjusted"), ("adjusted", "PRIn", "PRIn, adjusted")]
KEY[0] = ("level", "R825", "NIR band (R825), level")
fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), sharey=True)
LS = {"Karadzhandal": "-", "LateVavilov": "--", "OlmoO35-11": ":", "SochalKaraKash": "-."}
for ax, (ver, f, lab) in zip(axs.flat, KEY):
    tt = T if ver == "level" else T[1:]
    for e in ECOL:
        for v in RES:
            y = [S[(S.version == ver) & (S.dpi == t) & (S.feature == f) & (S.vine == v) & (S.exp == e)].rho.mean() for t in tt]
            ax.plot(range(len(tt)), y, color=ECOL[e], ls=LS[v], lw=1.4, marker="o", ms=3.5, alpha=0.85)
        m = [C[(C.version == ver) & (C.dpi == t) & (C.feature == f)].mean_rho.mean() for t in tt]
    ax.plot(range(len(tt)), [C[(C.version == ver) & (C.dpi == t) & (C.feature == f)].mean_rho.mean() for t in tt], color=INK, lw=2.6)
    ax.axhline(0, color=INK2, lw=0.7); ax.set_xticks(range(len(tt))); ax.set_xticklabels(tt); ax.set_title(lab, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for a in axs[:, 0]: a.set_ylabel("ρ with hyphae at 6 dpi")
h = [plt.Line2D([], [], color=ECOL[e], lw=1.6) for e in ECOL] + [plt.Line2D([], [], color=INK2, ls=LS[v]) for v in RES] + [plt.Line2D([], [], color=INK, lw=2.6)]
fig.legend(h, list(ECOL) + RES + ["mean of the 8"], loc="upper right", ncol=7, fontsize=8, bbox_to_anchor=(0.995, 0.965))
fig.suptitle("How the link with 6 dpi severity develops over the scan days, per genotype", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(d0 / "fig_days_lines.png", dpi=140); plt.close(fig)

for ver, _ in VER:
    for t in (T if ver == "level" else T[1:]):
        x = C[(C.version == ver) & (C.dpi == t)].head(15)
        rows_out.append(x.assign(rank=range(1, len(x) + 1)))
pd.concat(rows_out).to_csv(d0 / "days_top.csv", index=False)
pd.set_option("display.width", 250)
for ver in ("level", "adjusted", "change"):
    for t in (T if ver == "level" else T[1:]):
        x = C[(C.version == ver) & (C.dpi == t)]
        print(f"{ver:8s} {t}: n features with >=7/8 same sign and |mean rho|>=0.25: {int(((x.n_same_sign >= 7) & (x.mean_rho.abs() >= 0.25)).sum())};  top: " +
              ", ".join(f"{r.feature} {r.mean_rho:+.2f} ({r.n_same_sign}/8)" for r in x.head(5).itertuples()))

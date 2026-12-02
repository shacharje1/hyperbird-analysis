"""Figure for exp45_leaf_veins.py: leaf traits at 0 dpi vs defense / disease, Exp4 and Exp5.
Usage: exp45_leaf_veins_fig.py LEAF_TRAITS_DIR
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SA = Path("/path/to/analysis")
RES = {"Exp4": SA / "Exp4_analysis/exp4_pipeline/results", "Exp5": SA / "Exp5_analysis/exp5_pipeline/results"}
MASK = {"Exp4": SA / "Exp4_analysis/batch_v1/masks", "Exp5": SA / "Exp5_analysis/batch_v1/masks"}
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False})
d0 = Path(sys.argv[1])
D = pd.read_csv(d0 / "leaf_traits_0dpi.csv", dtype={"cond": str}); R = pd.read_csv(d0 / "leaf_trait_tests.csv")
D = D[D.group != "Chardonnay"].copy(); D["rep"] = D.leaf.str.split("_").str[-1].astype(int)
D["cls"] = np.where(D.hyphae_10dpi >= 50, "diseased", np.where(D.hyphae_10dpi < 25, "defended", "mid"))

fig = plt.figure(figsize=(15, 9.5))
gs = fig.add_gridspec(2, 1, height_ratios=[0.85, 1.15], hspace=0.22)
top = gs[0].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.08], wspace=0.05)
bot = gs[1].subgridspec(1, 3, width_ratios=[1, 1, 1.3], wspace=0.32)

# A: example NDVI maps, same vine, median disk of each class
k = 0
for e in RES:
    ix = pd.read_csv(RES[e] / "pixel/indices.csv", dtype={"cond": str}); ix = ix[ix.dpi == "0 dpi"].drop_duplicates("id")
    x = D[(D.exp == e) & (D.group == "LateVavilov")]
    for cls in ("defended", "diseased"):
        c = x[x.cls == cls].dropna(subset=["vein_frac"])
        r = c.iloc[(c.vein_frac - c.vein_frac.median()).abs().argsort().iloc[0]]
        q = ix[ix.id == r.id].iloc[0]
        z = np.load(MASK[e] / f"{q.folder.replace('/', '__')}__{q['name']}.npz"); sh = tuple(z["shape_bin"])
        core = np.unpackbits(z["core"])[:sh[0] * sh[1]].reshape(sh).astype(bool)
        ax = fig.add_subplot(top[k]); k += 1
        im = ax.imshow(np.where(core, z["ndvi_bin"].astype(float), np.nan), cmap="Greys_r", vmin=0.45, vmax=0.8)
        ax.set_title(f"{e} · {cls}", loc="left", color=ECOL[e])
        ax.text(0.02, -0.06, f"hyphae {r.hyphae_10dpi:.0f} % · vein area {100 * r.vein_frac:.0f} % · NIR {r.NIR:.2f}",
                transform=ax.transAxes, fontsize=8, color=INK2, va="top")
        ax.axis("off")
cax = fig.add_subplot(top[4]); cb = fig.colorbar(im, cax=cax); cb.set_label("NDVI at 0 dpi"); cb.outline.set_visible(False)
fig.text(0.01, 0.95, "A · LateVavilov disks at 0 dpi (the disk closest to its class median): veins are the dark lines",
         fontsize=10, fontweight="bold")


def leaf_level(e, t, y="hyphae_10dpi"):
    L = D[D.exp == e].groupby(["group", "leaf"])[[t, y]].mean().reset_index()
    L["xr"] = L[t] - L.groupby("group")[t].transform("mean"); L["yr"] = L[y] - L.groupby("group")[y].transform("mean")
    return L


for j, (t, lab) in enumerate((("vein_frac", "vein area fraction (leaf mean − vine mean)"),
                             ("NIR", "NIR 760–880 nm (leaf mean − vine mean)"))):
    ax = fig.add_subplot(bot[j])
    for e in RES:
        L = leaf_level(e, t); rho, p = stats.spearmanr(L.xr, L.yr)
        ax.scatter(L.xr, L.yr, s=34, color=ECOL[e], alpha=0.8, edgecolor=SURF, lw=0.8, label=f"{e}: ρ = {rho:+.2f}, p = {p:.0e}")
    ax.axhline(0, color=GRID, lw=1, zorder=0); ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.set_xlabel(lab); ax.set_ylabel("hyphae at 10 dpi, % (leaf − vine mean)" if j == 0 else "")
    ax.legend(fontsize=8, loc="upper left" if j == 0 else "lower left")
    ax.set_title("B · Vein area vs disease, per leaf" if j == 0 else "C · NIR vs disease, per leaf", loc="left")

# D: disk-level effect per trait (OLS with vine + isolate, SE clustered by leaf), hyphae split
ax = fig.add_subplot(bot[2])
TR = [("vein_frac", "vein area"), ("vein_len", "vein length / area"), ("areole_n", "areoles / area"), ("major_frac", "major-vein area"),
      ("major_width", "major-vein width"), ("vein_contrast", "vein contrast"), ("ndvi_tex", "NDVI texture"), ("NIR", "NIR"),
      ("NDVI", "NDVI"), ("CIgreen", "CIgreen"), ("ARI", "ARI (anthocyanin)"), ("frac_offangle", "curl (off-angle area)"),
      ("tissue_px", "flat disk area"), ("lesion_frac", "pale area")]
y = np.arange(len(TR))[::-1]
for o, e in enumerate(RES):
    r = R[(R.exp == e) & (R.split == "hyphae") & (R.scope == "resistant")].set_index("trait").loc[[t for t, _ in TR]]
    sig = r.disk_q < 0.05
    ax.scatter(r.disk_d, y + (0.17 if o == 0 else -0.17), s=40, color=ECOL[e], label=e,
               facecolor=np.where(sig, ECOL[e], SURF), edgecolor=ECOL[e], lw=1.4, zorder=3)
ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(y); ax.set_yticklabels([l for _, l in TR])
for i in range(len(TR)): ax.axhline(i, color=GRID, lw=0.5, zorder=0)
ax.set_xlabel("diseased − defended (SD units), given vine and isolate")
ax.set_title("D · Every trait, disk level (filled = FDR q < 0.05)", loc="left"); ax.legend(fontsize=8, loc="lower right")
fig.suptitle("Diseased disks come from leaves that were already different at 0 dpi: more visible veins, lower NIR, less green",
             x=0.01, y=0.995, ha="left", fontsize=11.5, fontweight="bold")
fig.text(0.01, 0.005, "Resistant vines only. Class from BlackBird hyphae at 10 dpi (defended < 25 %, diseased ≥ 50 %). "
         "Veins measured on the 0 dpi NDVI map (Sato ridge filter, same threshold for every disk); this measures how visible the veins are, not a count of veins.",
         fontsize=8, color=INK2)
fig.savefig(d0 / "fig_leaf_traits.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# leaf number figure
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
VC = {"Karadzhandal": "#2a78d6", "LateVavilov": "#eb6834", "OlmoO35-11": "#1baf7a", "SochalKaraKash": "#6250d6"}
for ax, e in zip(axs, RES):
    L = D[D.exp == e].groupby(["group", "rep"]).hyphae_10dpi.mean().reset_index()
    for v, c in VC.items():
        s = L[L.group == v]; rho, p = stats.spearmanr(s.rep, s.hyphae_10dpi)
        ax.plot(s.rep, s.hyphae_10dpi, "-o", color=c, lw=1.5, ms=5, label=f"{v} (ρ {rho:+.2f})")
    ax.set_title(f"{e} · disease by leaf number", loc="left"); ax.set_xlabel("leaf number (rep)"); ax.legend(fontsize=7.5)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("mean hyphae at 10 dpi, %")
fig.tight_layout(); fig.savefig(d0 / "fig_leaf_number.png", dpi=150); plt.close(fig)
print("ok")

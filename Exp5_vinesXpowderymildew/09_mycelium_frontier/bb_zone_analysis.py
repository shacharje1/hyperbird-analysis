"""Exp5 zone test: HyperBird pixels on / near / mid-distance from mycelium vs far-away leaf pixels on the same disk and day.
contrast  = zone / far - 1 (%, bands) or zone - far (indices), per disk, per day
null      = same footprint rotated 180 deg on the same disk (controls for position on the disk)
specific  = real contrast - null contrast; tested across leaves (disks of one leaf averaged), Wilcoxon signed-rank
footprint = 'same' at 6 dpi (mycelium seen that day); 'fut6' at 0-3 dpi (where the 6 dpi colony will be)
usage: bb_zone_analysis.py bb_align/zones.csv OUTDIR
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
z = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(src.parent / "zones_per_disk/*.csv")))], ignore_index=True)
BANDS = {"blue": (450, 490), "green": (545, 555), "red": (660, 680), "red edge": (700, 740), "NIR": (760, 880)}
bc = [c for c in z.columns if c[0] == "b" and c[1:].isdigit()]; nm = np.array([int(c[1:]) for c in bc])
for b, (lo, hi) in BANDS.items(): z[b] = z[[c for c, w in zip(bc, nm) if lo <= w <= hi]].mean(axis=1)
IDX = ["NDVI", "PRI", "ARI", "CIgreen", "PSRI"]; FE = list(BANDS) + IDX
z["id"] = z["tail"].str[:3].astype(int)
m = pd.read_csv("exp5_pipeline/results/blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
z = z.join(m[["group", "leaf", "hyphae_10dpi", "spores_10dpi"]], on="id")
z["cls"] = np.where(z.hyphae_10dpi >= 50, "diseased", np.where(z.hyphae_10dpi < 25, "defended", "mid"))
z["vine"] = np.where(z.group == "Chardonnay", "Chardonnay", "resistant vines")
# quality gates
z = z[z.ncc_bb6 >= 0.15]
ok = np.ones(len(z), bool)
for t in (0, 1, 2, 3): ok &= ~((z.dpi == t) & ~(z[f"ncc_hb{t}_6"] >= 0.30))
z = z[ok & (z.n_px >= 500)]
far = z[z.zone == "far"].set_index(["tail", "dpi", "footprint", "variant"])[FE]
R = []
for zn in ("on", "near", "mid"):
    a = z[z.zone == zn].set_index(["tail", "dpi", "footprint", "variant"])
    f = far.reindex(a.index); c = a[FE].copy()
    for b in BANDS: c[b] = 100 * (a[b] / f[b] - 1)
    for i in IDX: c[i] = a[i] - f[i]
    c["zone"] = zn; R.append(c.dropna().reset_index())
C = pd.concat(R).join(z.drop_duplicates("tail").set_index("tail")[["leaf", "group", "cls", "vine"]], on="tail")
C.to_csv(out / "zone_contrasts_per_disk.csv", index=False)
W = C.pivot_table(index=["tail", "leaf", "group", "cls", "vine", "dpi", "footprint", "zone"], columns="variant", values=FE)
W = W.dropna(axis=0, how="any", subset=[(FE[0], "real"), (FE[0], "rot180")]).reset_index()
rep = open(out / "zone_report.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); rep.write(s + "\n")
def wp(x):
    x = np.asarray(x); x = x[np.isfinite(x)]
    return wilcoxon(x).pvalue if len(x) >= 6 and np.any(x != 0) else np.nan
rows = []
main = ((W.dpi < 6) & (W.footprint == "fut6")) | ((W.dpi == 6) & (W.footprint == "same"))
SUB = {"all disks": main, "diseased (>=50% hyphae 10 dpi)": main & (W.cls == "diseased"), "defended (<25%)": main & (W.cls == "defended"),
       "Chardonnay": main & (W.vine == "Chardonnay"), "resistant vines": main & (W.vine == "resistant vines"),
       "mycelium already seen that day (1-3 dpi)": ~main}
for sn, sel in SUB.items():
    Ws = W[sel]
    for (t, fp, zn), g in Ws.groupby(["dpi", "footprint", "zone"]):
        for f in FE:
            L = g.groupby("leaf")[[(f, "real"), (f, "rot180")]].mean()
            real, null = L[(f, "real")], L[(f, "rot180")]; sp = real - null
            rows.append(dict(subset=sn, dpi=t, footprint=fp, zone=zn, feature=f, n_disks=len(g), n_leaves=len(L), real=real.mean(), null=null.mean(), real_median=real.median(),
                             specific=sp.mean(), specific_median=sp.median(), p_real=wp(real), p_specific=wp(sp), frac_pos=(sp > 0).mean()))
S = pd.DataFrame(rows); S.to_csv(out / "zone_summary.csv", index=False)
P(f"disks after quality gates: {W["tail"].nunique()} ; leaves {W.leaf.nunique()}")
P("units: bands = % difference from far pixels of the same disk; indices = absolute difference. specific = real - rotated-footprint null. p = Wilcoxon across leaves\n")
for sn in SUB:
    P("=" * 8, sn)
    for zn in ("on", "near", "mid"):
        P(f"-- zone {zn}")
        for f in FE:
            s = S[(S.subset == sn) & (S.zone == zn) & (S.feature == f)].sort_values("dpi")
            if not len(s): continue
            P(f"  {f:9s}" + "  ".join(f"{int(r.dpi)}dpi {r.specific_median:+.2f} (real {r.real_median:+.2f}, p={r.p_specific:.3g}, n={r.n_leaves})" for r in s.itertuples()))
# figures
T = [0, 1, 2, 3, 6]; ZC = {"on": "#b0214a", "near": "#eb6834", "mid": "#eda100"}
ZL = {"on": "on mycelium", "near": "10–150 µm around", "mid": "160–600 µm around"}
for sn, fn in [("all disks", "all"), ("diseased (>=50% hyphae 10 dpi)", "diseased"), ("defended (<25%)", "defended"), ("Chardonnay", "chardonnay"), ("resistant vines", "resistant")]:
    fig, ax = plt.subplots(2, 5, figsize=(19, 7.5), sharex=True)
    for k, f in enumerate(FE):
        a = ax[k // 5, k % 5]
        for zn in ZC:
            s = S[(S.subset == sn) & (S.zone == zn) & (S.feature == f)].set_index("dpi").reindex(T)
            a.plot(T, s.specific_median, "-o", color=ZC[zn], label=ZL[zn], lw=2, ms=5)
            sig = s.p_specific < 0.05
            a.plot(np.array(T)[sig.values], s.specific_median[sig.values], "o", ms=13, mfc="none", mec=ZC[zn], mew=1.6)
        a.axhline(0, color="k", lw=.8); a.axvline(4.5, color="gray", ls=":", lw=1)
        a.set_title(f + (" (% vs far)" if f in BANDS else " (difference vs far)"), fontsize=11); a.set_xticks(T)
        if k >= 5: a.set_xlabel("days after inoculation")
    ax[0, 0].legend(fontsize=9, frameon=False)
    n = S[(S.subset == sn) & (S.zone == "on") & (S.feature == "NIR")].set_index("dpi").n_leaves.reindex(T)
    fig.suptitle(f"Exp5 — tissue at the mycelium vs far-away tissue on the same disk — {sn}\n"
                 f"0–3 dpi: place where the 6 dpi colony will be; 6 dpi: mycelium seen that day. Rotated-footprint null subtracted. "
                 f"Ring = p<0.05 across leaves (n = {', '.join(str(int(x)) if x == x else '0' for x in n)})", fontsize=11)
    fig.tight_layout(); fig.savefig(out / f"fig_zone_{fn}.png", dpi=130); plt.close(fig)
# spectrum of the specific contrast, all disks, zone on + near
z2 = z.set_index(["tail", "dpi", "footprint", "variant", "zone"])[bc]
fig, ax = plt.subplots(1, 3, figsize=(18, 5), sharey=True); TC = dict(zip(T, ["#2a78d6", "#1baf7a", "#eda100", "#eb6834", "#b0214a"]))
lf = z.drop_duplicates("tail").set_index("tail").leaf
for a, zn in zip(ax, ("on", "near", "mid")):
    for t in T:
        try:
            d = {}
            for v in ("real", "rot180"):
                fpn = "same" if t == 6 else "fut6"; x = z2.xs((t, fpn, v, zn), level=("dpi", "footprint", "variant", "zone")); fz = z2.xs((t, fpn, v, "far"), level=("dpi", "footprint", "variant", "zone"))
                d[v] = 100 * (x / fz.reindex(x.index) - 1)
            sp = (d["real"] - d["rot180"]).dropna(); sp = sp.groupby(lf.reindex(sp.index).values).mean()
            a.plot(nm, sp.median(), color=TC[t], lw=2, label=f"{t} dpi (n={len(sp)})")
        except KeyError: pass
    a.axhline(0, color="k", lw=.8); a.set_title(ZL[zn]); a.set_xlabel("wavelength (nm)"); a.legend(fontsize=9, frameon=False)
ax[0].set_ylabel("reflectance, % difference from far pixels\n(rotated-footprint null subtracted)")
fig.suptitle("Exp5 — spectrum of tissue at the mycelium relative to far-away tissue on the same disk (all disks, median over leaves)")
fig.tight_layout(); fig.savefig(out / "fig_zone_spectrum.png", dpi=130)

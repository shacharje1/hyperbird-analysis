"""Exp5 frontier test, same-day mycelium only: HyperBird tissue inside / around the mycelium seen on that day's BlackBird image
vs far-away tissue (> 600 um from any mycelium) on the same disk and day.
contrast = zone / far - 1 (%) for bands, zone - far for indices; null = colony map rotated 180 deg; specific = real - null.
Tested across leaves (disks of a leaf averaged), Wilcoxon signed-rank; plotted value = median over leaves.
Browning measures (from the zone's median spectrum):
  BRI  = (1/R555 - 1/R705) / R755   browning reflectance index (Chivkunova et al. 2001): rises with brown oxidised phenolics
  red/green = R675 / R555 ; blue/green = R465 / R555 ; PSRI = (R675 - R505) / R755 ; NIR = mean 760-880 nm
  White mycelium lifts blue AND red together; browning lifts red but not blue, lowers green and NIR.
  brown px % = share of the zone's pixels with red/green above the far tissue's 95th percentile, blue/green below its 75th percentile and
               NIR below its median (red lifted without blue, darker NIR); white px % = red/green and blue/green both above the far 95th percentile.
usage: bb_zone_day_analysis.py bb_align/day/zones.csv OUTDIR
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

z = pd.read_csv(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
BANDS = {"blue": (450, 490), "green": (545, 555), "red": (660, 680), "red edge": (700, 740), "NIR": (760, 880)}
bc = [c for c in z.columns if c[0] == "b" and c[1:].isdigit()]; nm = np.array([int(c[1:]) for c in bc])
for b, (lo, hi) in BANDS.items(): z[b] = z[[c for c, w in zip(bc, nm) if lo <= w <= hi]].mean(axis=1)
z["BRI"] = (1 / z.b555 - 1 / z.b705) / z.b755
z["red/green"] = z.b675 / z.b555; z["blue/green"] = z.b465 / z.b555; z["PSRI"] = (z.b675 - z.b505) / z.b755
z["brown px %"] = 100 * z.f_brown; z["white px %"] = 100 * z.f_white
IDX = ["NDVI", "PRI", "ARI", "CIgreen", "PSRI", "BRI", "red/green", "blue/green", "brown px %", "white px %"]; FE = list(BANDS) + IDX
z["id"] = z["tail"].str[:3].astype(int)
m = pd.read_csv("exp5_pipeline/results/blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
z = z.join(m[["group", "leaf", "hyphae_10dpi"]], on="id")
z["leaf"] = z.leaf.fillna(z["tail"].str.split("_").str[1:3].str.join("_"))
z["cls"] = np.where(z.hyphae_10dpi >= 50, "diseased", np.where(z.hyphae_10dpi < 25, "defended", "mid"))
z = z[(z.ncc_bb >= 0.15) & (z.n_px >= 300)]
K = ["tail", "dpi", "variant"]; ZN = ["on", "r1", "r2", "r3"]
ZL = {"on": "inside mycelium", "r1": "10–150 µm", "r2": "160–300 µm", "r3": "310–600 µm"}
T = [1, 2, 3, 6]; TC = dict(zip(T, ["#1baf7a", "#eda100", "#eb6834", "#b0214a"]))
far = z[z.zone == "far"].set_index(K)
def contrast(cols, pct):
    R = []
    for zn in ZN:
        a = z[z.zone == zn].set_index(K); f = far.reindex(a.index)
        c = 100 * (a[cols] / f[cols] - 1) if pct else a[cols] - f[cols]
        c["zone"] = zn; R.append(c.dropna().reset_index())
    return pd.concat(R)
C = contrast(list(BANDS), True).merge(contrast(IDX, False), on=K + ["zone"]).merge(contrast(bc, True), on=K + ["zone"])
meta = z.drop_duplicates("tail").set_index("tail")[["leaf", "group", "cls"]]
W = C.set_index(K + ["zone"]).unstack("variant").dropna(subset=[("NIR", "real"), ("NIR", "rot180")])
SP = (W.xs("real", axis=1, level=1) - W.xs("rot180", axis=1, level=1)).reset_index().join(meta, on="tail")   # specific contrast per disk
RL = W.xs("real", axis=1, level=1).reset_index().join(meta, on="tail")
SP.drop(columns=bc).to_csv(out / "frontier_specific_per_disk.csv", index=False)
def wp(x):
    x = np.asarray(x); x = x[np.isfinite(x)]
    return wilcoxon(x).pvalue if len(x) >= 6 and np.any(x != 0) else np.nan
SUB = {"all disks": SP.cls.notna(), "diseased at 10 dpi (≥50 % hyphae)": SP.cls == "diseased", "defended at 10 dpi (<25 % hyphae)": SP.cls == "defended",
       "Chardonnay": SP.group == "Chardonnay", "resistant vines": SP.group != "Chardonnay"}
rows = []
for sn, sel in SUB.items():
    for (t, zn), g in SP[sel].groupby(["dpi", "zone"]):
        L = g.groupby("leaf")[FE].mean(); Lr = RL[sel & (RL.dpi == t) & (RL.zone == zn)].groupby("leaf")[FE].mean()
        for f in FE:
            rows.append(dict(subset=sn, dpi=t, zone=zn, feature=f, n_disks=len(g), n_leaves=len(L), specific=L[f].median(), real=Lr[f].median(),
                             p=wp(L[f]), frac_pos=(L[f] > 0).mean()))
S = pd.DataFrame(rows); S.to_csv(out / "frontier_summary.csv", index=False)
rep = open(out / "frontier_report.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); rep.write(s + "\n")
st = lambda p: "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
P("bands: % difference from far tissue; indices: absolute difference; rotated-map null subtracted; median over leaves; stars = Wilcoxon across leaves\n")
for sn in SUB:
    s = S[S.subset == sn]; P("=" * 6, sn, " leaves per day (zone r1):", s[(s.zone == "r1")].groupby("dpi").n_leaves.max().to_dict(), " disks:", s[s.zone == "r1"].groupby("dpi").n_disks.max().to_dict())
    for t in T:
        q = s[s.dpi == t]
        if not len(q): continue
        v = q.pivot(index="feature", columns="zone", values="specific").reindex(FE)[[c for c in ZN if c in q.zone.unique()]]
        p = q.pivot(index="feature", columns="zone", values="p").reindex(FE)[v.columns]
        P(f"-- {t} dpi"); P((v.round(3).astype(str) + p.map(st)).to_string())
# figures
def fig_idx(sn, fn, feats, title):
    s = S[S.subset == sn]; n = len(feats); nc = 4 if n > 5 else n; nr = int(np.ceil(n / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.9 * nr), squeeze=False)
    for k, f in enumerate(feats):
        a = ax[k // nc, k % nc]
        for t in T:
            q = s[(s.dpi == t) & (s.feature == f)].set_index("zone").reindex(ZN)
            if q.specific.notna().sum() == 0: continue
            a.plot(range(4), q.specific, "-o", color=TC[t], lw=2, ms=5, label=f"{t} dpi (n={int(np.nanmax(q.n_leaves))})")
            sig = (q.p < 0.05).values; a.plot(np.arange(4)[sig], q.specific[sig], "o", ms=13, mfc="none", mec=TC[t], mew=1.6)
        a.axhline(0, color="k", lw=.8); a.set_xticks(range(4)); a.set_xticklabels(["inside", "10–150", "160–300", "310–600"], fontsize=9)
        a.set_title(f + (" (% vs far tissue)" if f in BANDS else " (difference vs far tissue)"), fontsize=11)
        if k // nc == nr - 1: a.set_xlabel("distance from mycelium edge (µm)")
    for k in range(n, nr * nc): ax[k // nc, k % nc].axis("off")
    ax[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Exp5 — {title} — {sn}\nmycelium located on the Blackbird image of the same day; rotated-map null subtracted; "
                 "median over leaves; ring = p<0.05", fontsize=11)
    fig.tight_layout(); fig.savefig(out / fn, dpi=130); plt.close(fig)
def fig_spec(sn, fn):
    sel = SUB[sn]; fig, ax = plt.subplots(1, 4, figsize=(21, 4.8), sharey=True)
    for a, zn in zip(ax, ZN):
        for t in T:
            g = SP[sel & (SP.dpi == t) & (SP.zone == zn)]
            if g.leaf.nunique() < 5: continue
            L = g.groupby("leaf")[bc].mean(); a.plot(nm, L.median(), color=TC[t], lw=2, label=f"{t} dpi (n={len(L)})")
        a.axhline(0, color="k", lw=.8); a.set_title(ZL[zn]); a.set_xlabel("wavelength (nm)"); a.legend(fontsize=9, frameon=False)
    ax[0].set_ylabel("reflectance, % difference from far tissue\n(rotated-map null subtracted)")
    fig.suptitle(f"Exp5 — spectrum of tissue at the mycelium frontier relative to far-away tissue on the same disk and day — {sn} (median over leaves)")
    fig.tight_layout(); fig.savefig(out / fn, dpi=130); plt.close(fig)
for sn, tag in zip(SUB, ["all", "diseased", "defended", "chardonnay", "resistant"]):
    fig_spec(sn, f"fig_frontier_spectrum_{tag}.png")
    fig_idx(sn, f"fig_frontier_indices_{tag}.png", ["NDVI", "PRI", "ARI", "CIgreen", "PSRI", "BRI", "red/green", "blue/green"], "indices around the mycelium frontier")
    fig_idx(sn, f"fig_frontier_bands_{tag}.png", list(BANDS), "bands around the mycelium frontier")
    fig_idx(sn, f"fig_frontier_browning_{tag}.png", ["brown px %", "white px %", "BRI", "PSRI", "red/green", "blue/green", "NIR", "green"], "browning measures around the mycelium frontier")

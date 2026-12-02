"""UNFILTERED version (lesion and off-angle pixels kept; their masks outlined). PRIn on the disk at 0 dpi: the least vs most diseased disk per genotype (severity adjusted for isolate + vein density).

Per experiment, per genotype: pick the disks with the lowest and highest severity residual (rate residualised on isolate
dummies + vein_len, as in the stats). Show the PRIn map and its local deviation (PRIn - local mean, Gaussian sigma 4 binned-4 px,
same scale as the hotspot test), cropped to the disk. Lesion pixels, off-angle pixels and the rim are blank.
Out: pixel_pri/stats_0dpi/fig_diskmaps_nofilter_{Exp4,Exp5}.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import ndimage

SA = Path("/path/to/analysis/Exp5_analysis")
PX = SA / "pixel_pri"; out = PX / "stats_0dpi"
src = open(SA / "exp45_genotype_perday.py").read(); src = src[:src.index("rows = []")]
ns = {}; exec(compile(src.replace("out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)", "out = None"), "perday", "exec"), ns)
BATCH = {"Exp5": SA / "batch_v1", "Exp4": SA.parent / "Exp4_analysis" / "batch_v1"}
LT = pd.read_csv(SA / "leaf_traits/leaf_traits_0dpi.csv")
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash", "Chardonnay"]
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 8.5, "figure.facecolor": SURF, "savefig.facecolor": SURF})
dv = LinearSegmentedColormap.from_list("bo", ["#2a78d6", "#a9c8ee", "#f1f0ec", "#f4b597", "#eb6834"])
seq = plt.get_cmap("viridis").copy(); seq.set_bad(SURF); dv.set_bad(SURF)


def resid(y, X):
    ok = np.isfinite(y) & np.isfinite(X).all(1); r = np.full(len(y), np.nan)
    b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None); r[ok] = y[ok] - X[ok] @ b
    return r


def local_dev(m):
    ok = np.isfinite(m); x = np.where(ok, m, 0.0)
    num = ndimage.gaussian_filter(x, 4.0); den = ndimage.gaussian_filter(ok.astype(float), 4.0)
    return np.where(ok, m - num / np.maximum(den, 1e-6), np.nan)


def crop(m):
    ok = np.isfinite(m); r = np.where(ok.any(1))[0]; c = np.where(ok.any(0))[0]
    return m[r[0]:r[-1] + 1, c[0]:c[-1] + 1]


for e in ("Exp4", "Exp5"):
    J = pd.DataFrame([json.loads(p.read_text()) for p in (PX / e / "json").glob(f"{e}_*_0dpi__*.json")])
    J = J[~J.get("error", pd.Series(index=J.index, dtype=object)).notna()] if "error" in J else J
    J["id"] = J.name.str.extract(r"^(\d+)_")[0].astype(int); J = J.drop_duplicates("id").set_index("id")
    m, _ = ns["load"](ns["EXP"][e])
    m = m.join(LT[LT.exp == e].set_index("id")[["vein_len"]], how="left")
    fig, axs = plt.subplots(len(VINES), 4, figsize=(11.5, 3.0 * len(VINES)))
    for i, v in enumerate(VINES):
        d = m[(m.group == v) & m.rate.notna() & m.vein_len.notna()].copy()
        d["res"] = resid(d.rate.values, np.column_stack([pd.get_dummies(d.cond, dtype=float).values, d.vein_len.values]))
        d = d[d.index.isin(J.index)]
        for j, (lab, did) in enumerate((("least diseased", d.res.idxmin()), ("most diseased", d.res.idxmax()))):
            r = J.loc[did]
            key = f"{r.folder.replace('/', '__')}__{r['name']}"
            mp = np.load(PX / "nofilter" / e / "maps" / f"{key}.npz")["PRIn"].astype(float)
            z = np.load(BATCH[e] / "masks" / f"{key}.npz"); sh = tuple(z["shape_bin"])
            u = lambda k: np.unpackbits(z[k])[: sh[0] * sh[1]].reshape(sh).astype(bool)
            ok = np.isfinite(mp); rr = np.where(ok.any(1))[0]; cc = np.where(ok.any(0))[0]
            sl = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1))
            les, off = u("lesion")[sl], u("offangle")[sl]
            mp = mp[sl]; dev = local_dev(mp)
            a1, a2 = axs[i, 2 * j], axs[i, 2 * j + 1]
            im1 = a1.imshow(mp, cmap=seq, vmin=0.0, vmax=0.06)
            im2 = a2.imshow(dev, cmap=dv, norm=TwoSlopeNorm(0, -0.02, 0.02))
            for a in (a1, a2):
                a.contour(off, [0.5], colors="white" if a is a1 else INK2, linewidths=0.6)
                a.contour(les, [0.5], colors="#e3342f", linewidths=0.8)
            a2.set_title(f"local deviation\noff-angle {off[np.isfinite(mp)].mean():.0%} · lesion {les[np.isfinite(mp)].mean():.0%}",
                         fontsize=8.5, loc="left", color=INK2)
            for a in (a1, a2): a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
            a1.set_title(f"{v} · {lab}\n{d.loc[did, 'cond']} · {d.loc[did, 'rate']:.1f} %/day hyphae · PRIn {r.PRIn_mean:.3f}", fontsize=8.5, loc="left", color=INK)
            a2.text(0.02, 0.02, f"local SD {r.PRIn_res_sd:.4f}", transform=a2.transAxes, fontsize=7.5, color=INK)
    fig.subplots_adjust(left=0.01, right=0.88, top=0.93, bottom=0.01, hspace=0.25, wspace=0.04)
    c1 = fig.add_axes([0.9, 0.55, 0.015, 0.3]); fig.colorbar(im1, cax=c1).set_label("PRIn")
    c2 = fig.add_axes([0.9, 0.15, 0.015, 0.3]); fig.colorbar(im2, cax=c2).set_label("PRIn − local mean")
    fig.suptitle(f"{e} · PRIn on the disk at 0 dpi: least vs most diseased disk per genotype\n"
                 "(severity adjusted for isolate + vein density; all tissue kept · red outline = lesion mask, white/grey outline = off-angle mask)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11,
                 color={"Exp4": "#1baf7a", "Exp5": "#6250d6"}[e])
    fig.savefig(out / f"fig_diskmaps_nofilter_{e}.png", dpi=120); plt.close(fig)
    print(e, "ok")

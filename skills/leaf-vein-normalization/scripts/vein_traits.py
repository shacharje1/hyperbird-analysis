"""Vein traits per leaf disk from the NDVI map of one scan (use the FIRST scan of each disk).

Input: the per-cube mask files of hyperbird-image-analysis/batch_spectra.py (masks/*.npz; NDVI map binned 4 x 4,
about 42 um per pixel, keys ndvi_bin, core, offangle, shape_bin). Veins have lower NDVI than the lamina, so they are
dark ridges in the NDVI map.

How veins are found
  area used    disk core, without too-bright ("off-angle": curled, folded) pixels, eroded 8 px
  all veins    Sato ridge filter (dark ridges), sigma 1 and 2 px; vein = response above the FINE level
  major veins  Sato ridge filter, sigma 4 and 6 px; response above the MAJOR level; only pieces at least 60 px long
  the levels   percentiles of the filter response pooled over the disks given in ONE call (default 80th and 95th,
               from 3,000 random pixels of every third disk). Every disk of the call is measured with the same level.
               Pass --thresholds FINE,MAJOR to reuse the levels of an earlier run (needed to compare runs).

Traits (vein_traits.csv, one row per mask file)
  vein_frac      share of the area on veins
  vein_len       vein skeleton length per 1000 px of area (vein density)   <- the covariate used for normalisation
  areole_n       enclosed lamina patches per 10,000 px; areole_area = their median size (px)
  major_frac     share of the area on major veins; major_len = their skeleton length per 1000 px;
                 major_width = mean width (px)
  vein_contrast  lamina NDVI minus NDVI on the vein skeleton (how distinct the veins are)
  ndvi_tex       median local SD (5 px) of NDVI in the lamina

Usage
  vein_traits.py OUT --masks NAME=MASKDIR:GLOB [NAME2=MASKDIR2:GLOB2 ...] [--thresholds FINE,MAJOR]
                 [--fine-pct 80] [--major-pct 95] [--keep-offangle] [--sheet 12]
  e.g. vein_traits.py veins --masks Exp4=Exp4/batch_v1/masks:'*_0dpi__raw__*.npz' Exp5=Exp5/batch_v1/masks:'*_0dpi__raw__*.npz'
Out: vein_traits.csv, thresholds.json, skipped.csv, vein_check_sheet.png (look at it before using the traits).
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.filters import sato
from skimage.morphology import skeletonize

p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("--masks", nargs="+", required=True)
p.add_argument("--thresholds"); p.add_argument("--fine-pct", type=float, default=80); p.add_argument("--major-pct", type=float, default=95)
p.add_argument("--keep-offangle", action="store_true", help="do not remove too-bright pixels from the area")
p.add_argument("--min-area", type=int, default=20000, help="disks with less usable area (px) are skipped and listed")
p.add_argument("--sheet", type=int, default=12, help="disks on the check sheet (0 = none)")
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)


def bits(z, k, sh):
    return np.unpackbits(z[k])[:sh[0] * sh[1]].reshape(sh).astype(bool)


def maps(f):
    z = np.load(f); sh = tuple(z["shape_bin"])
    core = bits(z, "core", sh)
    if not a.keep_offangle and "offangle" in z.files:
        core = core & ~bits(z, "offangle", sh)
    valid = ndimage.binary_erosion(core, iterations=8)
    nd = z["ndvi_bin"].astype(np.float32)
    fill = np.nanmedian(nd[valid]) if valid.sum() else 0.6
    ndf = np.where(core & np.isfinite(nd), nd, fill)
    return nd, valid, sato(ndf, sigmas=[1, 2], black_ridges=True), sato(ndf, sigmas=[4, 6], black_ridges=True)


def veins(nd, valid, s, b, TS, TB):
    vein = (s > TS) & valid
    maj = (b > TB) & valid
    Lm, nm = ndimage.label(maj)
    if nm:
        lens = np.array([max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) for sl in ndimage.find_objects(Lm)])
        maj = np.isin(Lm, np.where(lens >= 60)[0] + 1)
    return vein, maj


REC = []
for spec in a.masks:
    name, rest = spec.split("=", 1); d, _, g = rest.partition(":")
    fs = sorted(Path(d).glob(g or "*.npz"))
    if not fs: raise SystemExit(f"no mask files for {spec}")
    REC += [(name, f) for f in fs]
print("mask files", len(REC), {n: sum(r[0] == n for r in REC) for n in dict.fromkeys(r[0] for r in REC)})

if a.thresholds:
    TS, TB = map(float, a.thresholds.split(",")); src = "given"
else:
    rng = np.random.default_rng(0); ss, sb = [], []
    for e, f in REC[::3]:
        nd, valid, s, b = maps(f)
        if valid.sum() < 1000: continue
        ss.append(rng.choice(s[valid], 3000)); sb.append(rng.choice(b[valid], 3000))
    TS, TB = np.percentile(np.concatenate(ss), a.fine_pct), np.percentile(np.concatenate(sb), a.major_pct)
    src = f"pooled percentiles {a.fine_pct:g} / {a.major_pct:g} over {len(ss)} disks"
print(f"filter levels: fine {TS:.6f}, major {TB:.6f} ({src})")
json.dump(dict(fine=float(TS), major=float(TB), source=src, fine_pct=a.fine_pct, major_pct=a.major_pct, keep_offangle=a.keep_offangle,
               sato_sigmas_fine=[1, 2], sato_sigmas_major=[4, 6], major_min_length_px=60, erosion_px=8), open(out / "thresholds.json", "w"), indent=1)

rows, skipped = [], []
for e, f in REC:
    nd, valid, s, b = maps(f); A = int(valid.sum())
    if A < a.min_area:
        skipped.append(dict(exp=e, file=f.name, area_px=A)); continue
    vein, maj = veins(nd, valid, s, b, TS, TB)
    sk = skeletonize(vein)
    lam = valid & ~ndimage.binary_dilation(vein, iterations=1)
    L, n = ndimage.label(lam); sz = np.bincount(L.ravel())[1:]
    border = ndimage.binary_dilation(~valid, iterations=1)
    keep = np.setdiff1d(np.arange(1, n + 1), np.unique(L[border & (L > 0)])); ar = sz[keep - 1]; ar = ar[ar >= 4]
    msk = skeletonize(maj); edt = ndimage.distance_transform_edt(maj)
    ndv = np.nan_to_num(nd, nan=np.nanmedian(nd[valid]))
    loc_sd = np.sqrt(np.maximum(ndimage.uniform_filter(ndv ** 2, 5) - ndimage.uniform_filter(ndv, 5) ** 2, 0))
    rows.append(dict(exp=e, file=f.name, area_px=A, vein_frac=vein.sum() / A, vein_len=1000 * sk.sum() / A,
                     areole_n=1e4 * len(ar) / A, areole_area=np.median(ar) if len(ar) else np.nan,
                     major_frac=maj.sum() / A, major_len=1000 * msk.sum() / A,
                     major_width=2 * edt[msk].mean() if msk.sum() > 20 else np.nan,
                     vein_contrast=np.nanmedian(nd[lam]) - np.nanmedian(nd[sk]) if sk.sum() else np.nan,
                     ndvi_tex=np.median(loc_sd[lam])))
F = pd.DataFrame(rows); F.to_csv(out / "vein_traits.csv", index=False)
pd.DataFrame(skipped, columns=["exp", "file", "area_px"]).to_csv(out / "skipped.csv", index=False)
print(f"measured {len(F)}, skipped {len(skipped)} (usable area below {a.min_area} px; see skipped.csv)")
print(F.groupby("exp")[["area_px", "vein_frac", "vein_len", "major_frac", "vein_contrast"]].median().round(4).to_string())

if a.sheet and len(F):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pick = F.sort_values("vein_len").iloc[np.linspace(0, len(F) - 1, min(a.sheet, len(F))).round().astype(int)]
    lut = dict((f.name, f) for _, f in REC)
    n = len(pick); fig, ax = plt.subplots(2, n, figsize=(2.2 * n, 4.6), squeeze=False)
    for j, (_, r) in enumerate(pick.iterrows()):
        nd, valid, s, b = maps(lut[r.file]); vein, maj = veins(nd, valid, s, b, TS, TB)
        ys, xs = np.where(valid); sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        ax[0, j].imshow(nd[sl], cmap="gray", vmin=np.nanpercentile(nd[valid], 1), vmax=np.nanpercentile(nd[valid], 99))
        ov = np.zeros(nd[sl].shape + (4,)); ov[vein[sl]] = (1, .85, 0, .9); ov[maj[sl]] = (1, 0, 0, .9)
        ax[1, j].imshow(nd[sl], cmap="gray", vmin=np.nanpercentile(nd[valid], 1), vmax=np.nanpercentile(nd[valid], 99)); ax[1, j].imshow(ov)
        ax[0, j].set_title(f"{r.file[:28]}\nvein_len {r.vein_len:.0f}", fontsize=6)
        for k in (0, 1): ax[k, j].axis("off")
    fig.suptitle("Top: NDVI map. Bottom: yellow = veins, red = major veins. Disks ordered by vein density, lowest to highest", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "vein_check_sheet.png", dpi=130); print("wrote vein_check_sheet.png")

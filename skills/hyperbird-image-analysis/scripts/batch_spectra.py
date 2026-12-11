"""Batch: calibrated tissue mean/std spectra (400-900 nm) + RGB previews for every sample cube.

Same calibration as preview_cube.py: white averaged per (sample, band) inside the round white
target, black averaged over lines without light leak. Masks, found wherever the disk sits (no centred crop):
  green  = largest NDVI>0.4 component (+ nearby pieces split off by streaks), closed across pale veins, holes filled
  disk   = RANSAC circle fitted to the green outline -> includes lesions at the disk edge (spectra_mean.csv)
  lesion = disk pixels with NDVI < median green NDVI - LESION_DELTA; pale veins removed by opening,
           thin streak/edge-rim pieces dropped
Healthy-only spectra (disk minus lesion) go to spectra_mean_green.csv. Masks saved per cube in masks/.
--edge-shrink R: spectra come from the disk eroded by R x its inscribed radius (cut-edge rim, browning and
mixed edge pixels removed; HyperBird's own pipeline uses 0.05). Lesions are still detected on the whole disk.
Previews are true colour (CIE D65 -> sRGB from the full spectrum, colour.py), not three single bands.

Per-pixel SNV (Standard Normal Variate): every (binned) healthy pixel's spectrum is centred and scaled by its own
mean and SD over SNV_RANGE nm, then averaged per disk -> spectra_snv.csv; with a 2nd-order baseline removed
afterwards (SNV + detrend) -> spectra_snvdt.csv. Removes brightness from leaf angle, curvature, folds and shading
pixel by pixel. Use these only for the classifiers (PCA/PLS-DA/early detection), never for indices or colour.

Folded / curled disks. Built so that infection can NOT be mistaken for a fold:
  circle_fill   disk area / fitted-circle area (a folded-over flap leaves part of the circle empty). Pixels inside
                the circle that fail the NDVI test but do not look like the dish (dead brown tissue) still count
                as leaf, so big necrotic lesions do not lower it (circle_fill_ndvi = the NDVI-only value).
  frac_bright   healthy pixels whose NIR plateau, or NIR/green ratio (spectral shape), is > OFFANGLE_QC ABOVE the
                disk median: double layers (also shadowed ones), glare. Infection lowers NIR and/or raises the
                visible (chlorosis), so it moves both the other way -> safe to act on.
  frac_dark     healthy pixels > OFFANGLE_QC BELOW the median: shadows, steep slopes -- but also possibly an early
                infection patch, so it is reported only (QC), never used to flag or trim.
  folded        = circle_fill < FOLD_FILL or frac_bright > FOLD_OFF  (geometry + double layer only)
Bright pixels are tinted orange, dark ones blue in the previews. --trim-nir F drops healthy pixels more than F
(e.g. 0.2) ABOVE the median NIR (one-sided; --trim-dark makes it two-sided, not recommended for infection work);
lesion pixels are never trimmed; the mean spectrum of the trimmed pixels goes to spectra_trimmed.csv so
early_detection.py can check that trimming removes the same kind of pixels in both groups.
Which disks to exclude in the sensitivity run is decided per disk at the FIRST scan and confirmed by eye with
fold_review.py (blind contact sheet), not per scan -- see SKILL.md.
Resumable: finished cubes are skipped.

Usage: .venv/bin/python batch_spectra.py /Volumes/HDD012 inventory.csv batch_out [--only-first]
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.measure import CircleModel, ransac, regionprops, label as sk_label
from spectral.io import envi

from preview_cube import CHUNK, BIN, SAT, nearest, ref_stats, white_target_mask, black_good_lines
from colour import to_srgb

WL_MIN, WL_MAX, NDVI_THR = 400.0, 900.0, 0.4
# mask parameters, in binned pixels (1 binned px = BIN x BIN full-res px)
CLOSE_B = 4          # closing across pale veins (~30 px full-res)
JOIN_B = 15          # join green pieces this close to the main piece (streak-split disks)
MIN_GREEN_B = 2000   # below this there is no disk (empty well, failed scan)
BG_NDVI = 0.15       # dish background inside the fitted circle
LESION_DELTA = 0.12  # lesion = NDVI below (median green NDVI - this)
LESION_OPEN_B = 5    # opening that removes pale veins from the lesion mask
LESION_MIN_B = 150   # smallest lesion kept (~2400 full-res px)
STREAK_MINOR = 0.09  # lesion pieces thinner than this x radius are streaks/edge rims, not lesions
SNV_RANGE = (420.0, 900.0)  # bands used for each pixel's SNV mean/SD (noisy ends left out)
DETREND_ORDER = 2           # polynomial baseline removed after SNV (Barnes et al. 1989)
NIR_PLATEAU = (780.0, 900.0)  # brightness proxy for leaf angle / layers (insensitive to pigments)
VIS_GREEN = (530.0, 580.0)    # NIR / green = spectral SHAPE: a double layer raises it, a shadow does not change it
OFFANGLE_QC = 0.20          # QC: healthy pixel counts as off-angle if NIR plateau is >20% from the disk median
FOLD_FILL = 0.90            # folded if disk fills < 90% of its fitted circle ...
FOLD_OFF = 0.15             # ... or > 15% of healthy pixels are too BRIGHT (double layer); provisional, check previews
TISSUE_DIST = 0.25          # non-NDVI pixel inside the circle counts as leaf (brown tissue) if its spectrum differs
                            # from the dish ring outside the circle by > 25% (relative Euclidean distance, 450-900 nm)

# folder -> (white, black), relative to the drive root: from design.json
from design import REFS  # noqa: E402


def open_mm(hdr, raw=None):
    img = envi.open(str(hdr), image=str(raw) if raw else None)
    wl = np.array([float(w) for w in img.metadata["wavelength"]])
    return img.open_memmap(interleave="bip", writable=False), wl


def load_refs(root, folder, cache_dir, log):
    cache = cache_dir / (folder.replace("/", "__") + ".npz")
    if cache.exists():
        z = np.load(cache)
        return z["W"], z["K"], z["wmask"]
    wh, bl = (root / p for p in REFS[folder])
    white, wl = open_mm(wh)
    black, _ = open_mm(bl)
    log(f"[refs] {folder}: white target")
    wmask = white_target_mask(white, wl)
    log(f"[refs] {folder}: white mean")
    W, _, cnt = ref_stats(white, pix_ok=wmask)
    kgood = black_good_lines(black)
    log(f"[refs] {folder}: black mean ({(~kgood).sum()} leak lines dropped)")
    K, _, _ = ref_stats(black, line_ok=kgood)
    np.savez_compressed(cache, W=W, K=K, wmask=wmask, kgood=kgood)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].imshow(wmask, cmap="gray"); ax[0].set_title(f"{folder}: white target ({wmask.sum()} px, {(cnt > 0).sum()} cols)")
    ax[1].plot(wl, np.nanmean(W, 0), label="white"); ax[1].plot(wl, K.mean(0), label="black")
    ax[1].set(xlabel="nm", ylabel="counts"); ax[1].legend()
    fig.tight_layout(); fig.savefig(cache.with_suffix(".png"), dpi=80); plt.close(fig)
    return W, K, wmask


def leaf_masks(nb):
    """Masks on the binned (BIN x BIN) NDVI map. Returns green, disk, lesion (bool, binned) and circle info.

    green  : NDVI > NDVI_THR, closed across pale veins, plus pieces cut off by streaks that sit right
             next to the main piece (neighbouring wells are further away), holes filled
    disk   : circle fitted (RANSAC) to the green outline -- leaf disks are punched circles -- so lesions on
             the edge are inside; dish background (NDVI <= BG_NDVI) inside the circle is excluded
    lesion : disk pixels with NDVI < (median green NDVI - LESION_DELTA), opened to drop pale veins, minus
             thin pieces (minor axis < STREAK_MINOR * radius: white streaks/threads, cut-edge rims)
    """
    empty = np.zeros_like(nb, bool)
    g = ndimage.binary_opening(np.nan_to_num(nb) > NDVI_THR, iterations=1)
    g = ndimage.binary_closing(np.pad(g, CLOSE_B + 1), iterations=CLOSE_B)[CLOSE_B + 1:-CLOSE_B - 1, CLOSE_B + 1:-CLOSE_B - 1]
    lab, n = ndimage.label(g)
    if not n:
        return empty, empty, empty, None
    sizes = ndimage.sum(g, lab, range(1, n + 1))
    main = lab == 1 + np.argmax(sizes)
    near = np.unique(lab[ndimage.binary_dilation(main, iterations=JOIN_B) & g])
    keep = [k for k in near if k > 0 and sizes[k - 1] >= 0.005 * sizes.max()]
    green = ndimage.binary_fill_holes(np.isin(lab, keep))
    if green.sum() < MIN_GREEN_B:  # empty well / failed scan: no disk to fit
        return green, green, empty, None
    edge = green & ~ndimage.binary_erosion(green)
    pts = np.argwhere(edge)[:, ::-1].astype(float)
    H, Wd = nb.shape
    pts = pts[(pts[:, 0] > 0) & (pts[:, 0] < Wd - 1) & (pts[:, 1] > 0) & (pts[:, 1] < H - 1)]  # not the frame edge
    model, inl = ransac(pts, CircleModel, min_samples=3, residual_threshold=3, max_trials=500, rng=0)
    if model is None:
        return green, green, empty, None
    (xc, yc), r = model.center, model.radius
    yy, xx = np.mgrid[:H, :Wd]
    disk = ((xx - xc) ** 2 + (yy - yc) ** 2 <= (r - 1) ** 2) & np.isfinite(nb) & (nb > BG_NDVI)
    disk = ndimage.binary_opening(disk | green, iterations=2)
    med = np.nanmedian(nb[green])
    les = ndimage.binary_opening(disk & (nb < med - LESION_DELTA), iterations=LESION_OPEN_B)
    L = sk_label(les)
    lesion = np.zeros_like(les)
    for p in regionprops(L):
        if p.area >= LESION_MIN_B and p.axis_minor_length >= STREAK_MINOR * r:
            lesion[L == p.label] = True
    circ = (xx - xc) ** 2 + (yy - yc) ** 2 <= r ** 2  # clipped to the frame automatically
    circle = dict(xc=float(xc * BIN), yc=float(yc * BIN), r=float(r * BIN), inliers=float(inl.mean()),
                  green_median_ndvi=float(med), fill=float((disk & circ).sum() / max(circ.sum(), 1)))
    return green, disk, lesion, circle


def shrink(mask, ratio):
    """Erode a mask by ratio x its inscribed radius (distance-transform depth), like HyperBird's _shrink_masks."""
    if ratio <= 0 or not mask.any():
        return mask
    dist = ndimage.distance_transform_edt(mask)
    core = dist >= ratio * dist.max()
    return core if core.any() else mask


def snv_means(P, wl, chunk=16384):
    """Per-pixel SNV of P (n, B), averaged: returns (mean SNV spectrum, mean SNV+detrend spectrum)."""
    if not len(P):
        return np.full(len(wl), np.nan), np.full(len(wl), np.nan)
    r = (wl >= SNV_RANGE[0]) & (wl <= SNV_RANGE[1])
    x = (wl - wl[r].mean()) / wl[r].std()
    V = np.vander(x, DETREND_ORDER + 1)            # (B, order+1) polynomial baseline
    pinv = np.linalg.pinv(V[r])                     # fit on the SNV range only
    s1, s2 = np.zeros(len(wl)), np.zeros(len(wl))
    for i in range(0, len(P), chunk):
        Z = np.asarray(P[i:i + chunk], np.float64)
        mu, sd = Z[:, r].mean(1, keepdims=True), Z[:, r].std(1, keepdims=True)
        Z = (Z - mu) / np.maximum(sd, 1e-9)
        s1 += Z.sum(0)
        s2 += (Z - (Z[:, r] @ pinv.T) @ V.T).sum(0)
    return s1 / len(P), s2 / len(P)


def tissue_fill(binned, wl, green_b, disk_b, circle):
    """circle_fill counting non-NDVI pixels inside the circle as leaf when they do not look like the dish
    (dead / brown tissue): compared with the median spectrum of a ring just outside the fitted circle."""
    Lb, Sb = disk_b.shape
    xc, yc, r = circle["xc"] / BIN, circle["yc"] / BIN, circle["r"] / BIN
    yy, xx = np.mgrid[:Lb, :Sb]
    d2 = (xx - xc) ** 2 + (yy - yc) ** 2
    circ = d2 <= r ** 2
    ring = (d2 > (r + 3) ** 2) & (d2 <= (r + 8) ** 2) & ~green_b
    missing = circ & ~disk_b
    extra = np.zeros_like(missing)
    if ring.sum() >= 20 and missing.any():
        sel = (wl >= 450) & (wl <= 900)
        bg = np.median(binned[ring][:, sel], 0)
        dist = np.linalg.norm(binned[missing][:, sel] - bg, axis=1) / max(float(np.linalg.norm(bg)), 1e-6)
        extra[missing] = dist > TISSUE_DIST
    return float(((disk_b | extra) & circ).sum() / max(circ.sum(), 1))


BG_SMOOTH_B = 1.5        # smoothing of binned NDVI before looking for non-leaf areas inside the disk outline
BG_NDVI_MAX = 0.55       # only areas whose smoothed NDVI is below this are candidates
BG_MIN_B = 75            # smallest candidate area (binned pixels; ~1200 full-res px)
BG_DILATE_B = 4          # margin removed around a confirmed dish-like area
BG_RE_MAX = 1.3          # rule 2: red-edge ratio (R770-800 / R670-690) of a dish pixel is at most this x the dish ring's
BG_DILATE2_B = 2         # rule 2: margin (mixed pixels at the border of the dish area)
BG_BROWN = ((535, 555), (585, 605))   # rule 3: 'brown ratio' = R(585-605 nm) / R(535-555 nm)
BG_BROWN_MAX = 1.08      # rule 3: a dish pixel's brown ratio is at most this x the dish ring's (dead tissue: about 1.15-1.25 x)


def dish_like(binned, wl, ndvi_bin, green_b, disk_b, circle, rule=1):
    """Areas INSIDE the disk mask that are not leaf: large low-NDVI areas whose spectrum looks like the dish
    (agar, wet paper, plate) and not like tissue. The dish spectrum is the median of a ring just outside the fitted
    circle, as in tissue_fill(); a candidate area counts as dish when its median spectrum is within TISSUE_DIST of
    it. Dead or brown tissue differs from the dish and is KEPT (it is part of the disk). Returns a mask to remove.
    Rule 3 is the one to use (in the skill since 7 Dec 2026); rules 1 and 2 are kept only to compare.
    rule=2: rule 1 also removed pale veins, which are as bright as the dish. Veins are tissue and keep a
    chlorophyll red edge; plate and agar have almost none. So rule 2 decides per PIXEL: low NDVI, spectrum within TISSUE_DIST of the
    dish, AND red-edge ratio at most BG_RE_MAX x the dish ring's; connected areas of at least BG_MIN_B such pixels are removed.
    rule=3: rule 2 also removed dead, bleached tissue (no chlorophyll, so no red edge; checked against
    BlackBird images). Dead tissue is brown: its reflectance keeps rising from green to orange, while agar and plate have a weak
    green peak and fall. Rule 3 = rule 2 AND brown ratio R(585-605)/R(535-555) at most BG_BROWN_MAX x the dish ring's."""
    out = np.zeros_like(disk_b)
    if not circle:
        return out
    Lb, Sb = disk_b.shape
    xc, yc, r = circle["xc"] / BIN, circle["yc"] / BIN, circle["r"] / BIN
    yy, xx = np.mgrid[:Lb, :Sb]
    d2 = (xx - xc) ** 2 + (yy - yc) ** 2
    ring = (d2 > (r + 3) ** 2) & (d2 <= (r + 8) ** 2) & ~green_b & np.isfinite(binned[..., 0])
    if ring.sum() < 20:
        return out
    sel = (wl >= 450) & (wl <= 900)
    bg = np.nanmedian(binned[ring][:, sel], 0)
    cand = disk_b & (ndimage.gaussian_filter(np.nan_to_num(ndvi_bin.astype(np.float32)), BG_SMOOTH_B) < BG_NDVI_MAX)
    if rule in (2, 3):
        sm = lambda lo, hi: ndimage.gaussian_filter(np.nan_to_num(np.nanmean(binned[..., (wl >= lo) & (wl <= hi)], -1)), BG_SMOOTH_B)
        red, nir = sm(670, 690), sm(770, 800)
        re_bg = float(np.nanmedian(np.nanmean(binned[ring][:, (wl >= 770) & (wl <= 800)], 1)) / max(np.nanmedian(np.nanmean(binned[ring][:, (wl >= 670) & (wl <= 690)], 1)), 1e-6))
        dist = np.full(disk_b.shape, np.inf, np.float32)
        dist[cand] = np.linalg.norm(np.nan_to_num(binned[cand][:, sel], nan=1e3) - bg, axis=1) / max(float(np.linalg.norm(bg)), 1e-6)
        px = cand & (dist <= TISSUE_DIST) & (nir <= BG_RE_MAX * re_bg * np.maximum(red, 1e-6))
        if rule == 3:
            (g0, g1), (o0, o1) = BG_BROWN
            rb = np.nanmean(binned[ring][:, (wl >= o0) & (wl <= o1)], 1) / np.maximum(np.nanmean(binned[ring][:, (wl >= g0) & (wl <= g1)], 1), 1e-6)
            px &= sm(o0, o1) <= BG_BROWN_MAX * float(np.nanmedian(rb)) * np.maximum(sm(g0, g1), 1e-6)
        px = ndimage.binary_opening(px, iterations=1)
        lab, n = ndimage.label(px)
        if n:
            size = ndimage.sum(px, lab, np.arange(1, n + 1)); out = np.isin(lab, 1 + np.flatnonzero(size >= BG_MIN_B))
        return ndimage.binary_dilation(out, iterations=BG_DILATE2_B) & disk_b if out.any() else out
    lab, n = ndimage.label(cand)
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < BG_MIN_B:
            continue
        sp = np.nanmedian(binned[m][:, sel], 0)
        if np.linalg.norm(sp - bg) / max(float(np.linalg.norm(bg)), 1e-6) <= TISSUE_DIST:
            out |= m
    return ndimage.binary_dilation(out, iterations=BG_DILATE_B) & disk_b if out.any() else out


def process(raw_mm, wl, W, K, edge_shrink=0.0, trim_nir=0.0, trim_dark=False, bg_fix=False, also_shrink=None):   # bg_fix: False, True / 3 (rule 3, the one to use), 1 or 2 (older rules)
    L, S, B = raw_mm.shape
    denom = np.maximum(W - K, 1.0)
    ib = {k: nearest(wl, nm) for k, nm in dict(R=650, G=560, B=460, NIR=800, RED=670).items()}
    full = {k: np.empty((L, S), np.float32) for k in ib}
    Lb, Sb = L // BIN, S // BIN
    binned = np.zeros((Lb, Sb, B), np.float32)
    sat = 0
    for l0 in range(0, L, CHUNK):
        blk = np.asarray(raw_mm[l0:l0 + CHUNK])
        sat += int((blk >= SAT).sum())
        refl = (blk.astype(np.float32) - K) / denom
        for k, i in ib.items():
            full[k][l0:l0 + len(blk)] = refl[..., i]
        n = len(blk) // BIN * BIN
        binned[l0 // BIN:l0 // BIN + n // BIN] = refl[:n, :Sb * BIN].reshape(n // BIN, BIN, Sb, BIN, B).mean((1, 3))

    ndvi = (full["NIR"] - full["RED"]) / np.maximum(full["NIR"] + full["RED"], 1e-6)
    ndvi_bin = ndvi[:Lb * BIN, :Sb * BIN].reshape(Lb, BIN, Sb, BIN).mean((1, 3))
    green_b, disk_b, les_b, circle = leaf_masks(ndvi_bin)
    dish_b = dish_like(binned, wl, ndvi_bin, green_b, disk_b, circle, 3 if bg_fix is True else int(bg_fix)) if bg_fix else np.zeros_like(disk_b)
    disk_b = disk_b & ~dish_b                     # --bg-fix: dish-like areas inside the outline are not leaf
    les_b = les_b & disk_b
    core_b = shrink(disk_b, edge_shrink)
    # leaf angle / folds: NIR-plateau brightness of each healthy pixel relative to the disk median.
    # One-sided on purpose: folds/glare make pixels BRIGHTER (double layer), infection never does.
    healthy = core_b & ~les_b
    nir = binned[..., (wl >= NIR_PLATEAU[0]) & (wl <= NIR_PLATEAU[1])].mean(-1)
    med = np.median(nir[healthy]) if healthy.any() else np.nan
    ratio = nir / med if healthy.any() else np.ones_like(nir)
    # double layer = more NIR for the same colour (NIR / green up); also catches a shadowed double layer, which
    # brightness alone misses. Chlorosis and NIR loss both LOWER this ratio, so infection cannot trigger it either.
    shp = nir / np.maximum(binned[..., (wl >= VIS_GREEN[0]) & (wl <= VIS_GREEN[1])].mean(-1), 1e-6)
    sratio = shp / np.median(shp[healthy]) if healthy.any() else np.ones_like(nir)
    up_dev = np.maximum(ratio, sratio) - 1                 # one-sided: only "too bright / too NIR-heavy" counts
    bright_b = healthy & (up_dev > OFFANGLE_QC)
    dark_b = healthy & (ratio < 1 - OFFANGLE_QC)        # QC only: could be shadow OR an early infection patch
    if trim_nir > 0:
        trim_b = healthy & ((np.maximum(up_dev, 1 - ratio) if trim_dark else up_dev) > trim_nir)
    else:
        trim_b = np.zeros_like(healthy)
    use_b = core_b & ~trim_b
    px, px_h = binned[use_b], binned[use_b & ~les_b]
    snv, snvdt = snv_means(px_h, wl)
    q1, q3 = np.percentile(nir[healthy], [25, 75]) if healthy.any() else (np.nan, np.nan)
    nh = max(healthy.sum(), 1)
    fill = tissue_fill(binned, wl, green_b, disk_b, circle) if circle else None
    fold = dict(circle_fill=round(fill, 4) if circle else None,
                circle_fill_ndvi=round(circle["fill"], 4) if circle else None,
                frac_bright=round(float(bright_b.sum() / nh), 4), frac_dark=round(float(dark_b.sum() / nh), 4),
                frac_offangle=round(float((bright_b | dark_b).sum() / nh), 4),
                nir_cv=round(float((q3 - q1) / med), 4) if healthy.any() else None,
                trimmed_px=int(trim_b.sum()) * BIN * BIN, dish_px=int(dish_b.sum()) * BIN * BIN,
                dish_share=round(float(dish_b.sum() / max((disk_b | dish_b).sum(), 1)), 4),   # share of the disk mask removed by --bg-fix
                trimmed_frac=round(float(trim_b.sum() / nh), 4))
    reasons = ([f"circle_fill<{FOLD_FILL}"] if fill is not None and fill < FOLD_FILL else []) \
        + ([f"frac_bright>{FOLD_OFF}"] if fold["frac_bright"] > FOLD_OFF else [])
    fold["folded"] = bool(reasons)
    fold["fold_reason"] = "; ".join(reasons)
    nan = np.full(B, np.nan)
    up = lambda m: np.pad(np.repeat(np.repeat(m, BIN, 0), BIN, 1), ((0, L - Lb * BIN), (0, S - Sb * BIN)))
    vis = wl <= 780
    rgb_b = to_srgb(np.nan_to_num(binned[..., vis]), wl[vis]).astype(np.float32)  # true colour, binned
    rgb = np.repeat(np.repeat(rgb_b, BIN, 0), BIN, 1)
    rgb = np.pad(rgb, ((0, L - rgb.shape[0]), (0, S - rgb.shape[1]), (0, 0)))
    return dict(ndvi=ndvi, ndvi_bin=ndvi_bin, mask=up(disk_b), green=up(green_b), lesion=up(les_b), core=up(core_b),
                off=up(trim_b if trim_nir > 0 else bright_b), dark=up(dark_b), off_bin=bright_b | dark_b,
                bright_bin=bright_b, fold=fold, snv=snv, snvdt=snvdt,
                trimmed=np.nanmean(binned[trim_b], 0) if trim_b.any() else nan,
                masks_bin=(green_b, disk_b, les_b, core_b), circle=circle, rgb=rgb, sat=sat,
                mean=np.nanmean(px, 0) if len(px) else nan, std=np.nanstd(px, 0) if len(px) else nan,
                mean_green=np.nanmean(px_h, 0) if len(px_h) else nan,
                mean_also_shrink=(np.nanmean(binned[shrink(disk_b, also_shrink) & ~trim_b], 0)
                                  if also_shrink is not None and disk_b.any() else None))


def save_preview(path, rgb, mask, title, lesion=None, core=None, off=None, dark=None, thumb=None):
    """rgb: true-colour sRGB in [0, 1] (no stretching, so colours are comparable between cubes).
    off: too-bright (or trimmed) pixels, tinted orange; dark: too-dark pixels (QC only), tinted blue.
    thumb: also save a small UNTITLED true-colour crop of the disk there (blind fold review, fold_review.py)."""
    if thumb is not None and mask.any():
        ys, xs = np.nonzero(mask)
        pad = 40
        y0, y1 = max(ys.min() - pad, 0), ys.max() + pad
        x0, x1 = max(xs.min() - pad, 0), xs.max() + pad
        t = np.nan_to_num(np.clip(rgb[y0:y1:4, x0:x1:4], 0, 1))
        plt.imsave(thumb, t)
    s = slice(None, None, 2)
    r, m = rgb[s, s], mask[s, s]
    img = np.nan_to_num(np.clip(r, 0, 1)).copy()
    if off is not None:
        o = off[s, s]
        img[o] = 0.55 * img[o] + 0.45 * np.array([1.0, 0.5, 0.0])
    if dark is not None:
        o = dark[s, s]
        img[o] = 0.6 * img[o] + 0.4 * np.array([0.2, 0.4, 1.0])
    edge = m & ~ndimage.binary_erosion(m, iterations=2)
    img[edge] = (1, 1, 0)
    if core is not None and (core[s, s] != m).any():
        c = core[s, s]
        img[c & ~ndimage.binary_erosion(c, iterations=2)] = (0, 1, 1)
    if lesion is not None:
        le = lesion[s, s]
        img[le & ~ndimage.binary_erosion(le, iterations=2)] = (1, 0, 1)
    fig = plt.figure(figsize=(5.5, 5.2)); plt.imshow(img); plt.title(title, fontsize=9); plt.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def main(a):
    root, out = Path(a.root), Path(a.out)
    for d in ("cubes", "previews", "thumbs", "refs", "masks"):
        (out / d).mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    inv = pd.read_csv(a.inventory)
    inv = inv[~inv.name.str.contains("white|black", case=False) & inv.has_raw & inv.folder.isin(REFS)]
    skipped = inv[inv.has_hdr & ~inv.size_ok.astype(bool)]
    for _, r in skipped.iterrows():
        log(f"[skip] {r.folder}/{r['name']}: raw is {int(r.raw_bytes)} bytes, expected {int(r.expected_bytes)}")
    todo = inv[~inv.index.isin(skipped.index)].copy()
    todo["order"] = ~todo.index.isin(todo.groupby("folder").head(1).index)  # first cube of each folder first
    todo = todo.sort_values(["order", "folder", "name"])
    if a.only_first:
        todo = todo[~todo.order]
    if a.only:
        want = {x.strip() for x in a.only.split(";")}
        todo = todo[(todo.folder + "/" + todo.name).isin(want)]
    log(f"{len(todo)} cubes to process ({len(skipped)} skipped as truncated)")

    refs = {}
    t_start, done = time.time(), 0
    old = next(iter(sorted((out / "cubes").glob("*.json"))), None) if (out / "cubes").exists() else None
    if old is not None and int(json.loads(old.read_text()).get("bg_fix", 0) or 0) != int(a.bg_fix):
        raise SystemExit(f"This output folder holds cubes made with --bg-fix {int(json.loads(old.read_text()).get('bg_fix', 0) or 0)} (0 = no mask fix), but this run uses --bg-fix {int(a.bg_fix)}. "
                 "Mixing them would make disks incomparable. Use a new output folder, or pass the same --bg-fix value to finish this batch.")
    for _, r in todo.iterrows():
        key = f"{r.folder.replace('/', '__')}__{r['name']}"
        jpath = out / "cubes" / f"{key}.json"
        if jpath.exists():
            continue
        try:
            if r.folder not in refs:
                refs[r.folder] = load_refs(root, r.folder, out / "refs", log)
            W, K, wmask = refs[r.folder]
            raw = root / r.folder / f"{r['name']}.raw"
            hdr = root / r.folder / f"{r['name']}.hdr"
            borrowed = not r.has_hdr
            if borrowed:  # identical acquisition settings across the drive; borrow the folder's white header
                hdr = root / REFS[r.folder][0]
            t0 = time.time()
            raw_mm, wl = open_mm(hdr, raw)
            res = process(raw_mm, wl, W, K, a.edge_shrink, a.trim_nir, a.trim_dark, a.bg_fix, a.also_shrink)
            keep = (wl >= WL_MIN) & (wl <= WL_MAX)
            m = res["mask"]
            ys, xs = np.nonzero(m)
            cov = np.nonzero(~np.isnan(W[:, 0]))[0]
            rec = dict(folder=r.folder, name=r["name"], group=r.get("group"), cond=r.get("cond"),
                       rep=None if pd.isna(r.get("rep")) else str(int(r.get("rep"))),
                       header_borrowed=borrowed, tissue_px=int(m.sum()), green_px=int(res["green"].sum()),
                       lesion_px=int(res["lesion"].sum()),
                       lesion_frac=round(float(res["lesion"].sum() / max(m.sum(), 1)), 4),
                       edge_shrink=a.edge_shrink, core_px=int(res["core"].sum()),
                       circle=res["circle"], trim_nir=a.trim_nir, trim_dark=a.trim_dark, **res["fold"],
                       centroid_line=float(ys.mean()) if len(ys) else None,
                       centroid_sample=float(xs.mean()) if len(xs) else None,
                       extent=[int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())] if len(ys) else None,
                       touches_frame=bool(len(ys) and (ys.min() < 5 or ys.max() > m.shape[0] - 6)),
                       near_white_edge=bool(len(xs) and (xs.min() < cov.min() + 10 or xs.max() > cov.max() - 10)),
                       ndvi_median=float(np.nanmedian(res["ndvi"][m])) if m.any() else None,
                       saturated_px=res["sat"],
                       wavelength=wl[keep].round(3).tolist(),
                       mean=res["mean"][keep].round(5).tolist(), std=res["std"][keep].round(5).tolist(),
                       mean_green=res["mean_green"][keep].round(5).tolist(),
                       snv=res["snv"][keep].round(5).tolist(), snvdt=res["snvdt"][keep].round(5).tolist(),
                       seconds=round(time.time() - t0, 1))
            if a.trim_nir > 0:
                rec["trimmed"] = res["trimmed"][keep].round(5).tolist()
            if res["mean_also_shrink"] is not None:   # same pass, second edge-shrink setting (same trim; SNV files only for the main one)
                rec["mean_also_shrink"] = res["mean_also_shrink"][keep].round(5).tolist()
                rec["also_shrink"] = a.also_shrink
            rec["bg_fix"] = a.bg_fix
            gb, dbm, lb, cb = res["masks_bin"]  # binned resolution; upsample x BIN for full-res
            np.savez_compressed(out / "masks" / f"{key}.npz", bin=BIN, shape_bin=np.array(dbm.shape),
                                disk=np.packbits(dbm), lesion=np.packbits(lb), green=np.packbits(gb), core=np.packbits(cb),
                                offangle=np.packbits(res["off_bin"]), bright=np.packbits(res["bright_bin"]),
                                ndvi_bin=res["ndvi_bin"].astype(np.float16))
            save_preview(out / "previews" / f"{key}.png", res["rgb"], m,
                         f"{r.folder}/{r['name']}  NDVI~{rec['ndvi_median'] or float('nan'):.2f}  lesion {100 * rec['lesion_frac']:.1f}%"
                         + ("  FOLDED" if rec["folded"] else ""),
                         lesion=res["lesion"], core=res["core"], off=res["off"], dark=res["dark"],
                         thumb=out / "thumbs" / f"{key}.png")
            jpath.write_text(json.dumps(rec))
            done += 1
            el = time.time() - t_start
            log(f"[ok] {r.folder}/{r['name']}  tissue={rec['tissue_px']}  NDVI={rec['ndvi_median'] or float('nan'):.3f}"
                f"  lesion={100 * rec['lesion_frac']:.1f}%  {rec['seconds']}s  ({done} done, ~{el / done * (len(todo) - done) / 3600:.1f} h left)")
        except Exception as e:
            log(f"[error] {r.folder}/{r['name']}: {e}")
            (out / "cubes" / f"{key}.error.txt").write_text(traceback.format_exc())

    collect(out, log)


def collect(out, log):
    recs = [json.loads(p.read_text()) for p in sorted((out / "cubes").glob("*.json")) if not p.name.startswith("._")]
    if not recs:
        return
    wl = recs[0]["wavelength"]
    kinds = [k for k in ("mean", "std", "mean_green", "snv", "snvdt", "trimmed", "mean_also_shrink") if k in recs[0]]
    meta_cols = [k for k in recs[0] if k not in ("wavelength", "extent", "circle", *kinds)]
    meta = pd.DataFrame([{k: r[k] for k in meta_cols} for r in recs])
    for kind in kinds:
        df = pd.concat([meta[["folder", "name", "group", "cond", "rep"]],
                        pd.DataFrame([r[kind] for r in recs], columns=[f"{w:.2f}" for w in wl])], axis=1)
        df.to_csv(out / f"spectra_{kind}.csv", index=False)
    meta["low_tissue"] = meta.green_px < 0.5 * meta.groupby("folder").green_px.transform("median")  # empty well / failed scan
    if "frac_bright" in meta:   # relative fold flag: bright share unusual FOR THIS EXPERIMENT (fixed thresholds can flag most scans of a tissue)
        fb = meta.frac_bright.astype(float); med = fb.median(); rsd = 1.4826 * (fb - med).abs().median()
        meta["bright_cut_rel"] = round(float(med + 3 * rsd), 4)
        meta["folded_rel"] = (fb > med + 3 * rsd) | (meta.circle_fill.astype(float) < FOLD_FILL)
        share = float(meta.folded.mean())
        if share > 0.30:
            log(f"[collect] WARNING {100 * share:.0f} % of scans are flagged 'folded' by the fixed thresholds: they do not suit this tissue. "
                f"Use 'folded_rel' ({int(meta.folded_rel.sum())} scans; bright share > {med + 3 * rsd:.3f}) and confirm with fold_review.py.")
    meta.to_csv(out / "summary.csv", index=False)
    log(f"[collect] {len(recs)} cubes -> " + ", ".join(f"spectra_{k}.csv" for k in kinds) + ", summary.csv"
        + (f"  ({int(meta.folded.sum())} flagged folded)" if "folded" in meta else ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root"); p.add_argument("inventory"); p.add_argument("out")
    p.add_argument("--only-first", action="store_true", help="just the first cube of each folder (QC)")
    p.add_argument("--only", help='semicolon-separated "folder/name" list')
    p.add_argument("--edge-shrink", type=float, default=0.05,
                   help="erode the disk by this fraction of its inscribed radius before averaging. DEFAULT 0.05 since 11 Dec 2026 "
                        "(same as HyperBird's own ROIs); --edge-shrink 0 uses the whole disk (e.g. to match a batch made before that date). "
                        "Use a new output folder when changing it: finished cubes are skipped.")
    p.add_argument("--also-shrink", type=float, default=None,
                   help="also write spectra_mean_also_shrink.csv for this second edge-shrink value in the same pass "
                        "(e.g. --edge-shrink 0.05 --also-shrink 0 keeps old and new experiments comparable).")
    p.add_argument("--bg-fix", type=int, nargs="?", const=3, default=3, choices=[0, 1, 2, 3],
                   help="Mask fix: remove dish-like areas (agar, plate) that lie inside the disk outline of shrunken, curled or folded disks; veins and dead or brown tissue are kept. "
                        "ON BY DEFAULT since 7 Dec 2026 (rule 3); --bg-fix 0 switches it off (e.g. to match a batch made before that date). Rule 3: per pixel, low NDVI, dish-like spectrum, no red edge and not brown-shaped. "
                        "Older rules, only to compare: 1 = by area (also removes pale veins), 2 = rule 3 without the brown test (also removes dead bleached tissue). "
                        "Use a new output folder when changing it (the run stops if the folder holds cubes made with another setting); summary.csv gets dish_px and dish_share.")
    p.add_argument("--trim-dark", action="store_true",
                   help="also trim pixels that are too DARK in NIR (two-sided). Not recommended: an early infection "
                        "patch can be darker in NIR and would be trimmed away.")
    p.add_argument("--trim-nir", type=float, default=0.0,
                   help="drop healthy pixels whose NIR plateau is more than this fraction ABOVE the disk median "
                        "(double layers/glare from folds; e.g. 0.2; one-sided so infection is never trimmed). Use a new output folder when changing it.")
    main(p.parse_args())

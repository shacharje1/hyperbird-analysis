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

Folded / curled disks: per disk, circle_fill (disk area / fitted-circle area: a folded-over flap leaves part of
the circle empty), nir_cv (spread of NIR-plateau brightness inside the disk) and frac_offangle (healthy pixels
whose NIR plateau is > OFFANGLE_QC away from the disk median: steep/shadowed parts, double layers, glare) go to
summary.csv, with folded = circle_fill < FOLD_FILL or frac_offangle > FOLD_OFF. Off-angle pixels are tinted orange
in the previews. --trim-nir F drops healthy pixels whose NIR plateau is more than F (e.g. 0.2) away from the disk
median from all spectra (lesion pixels are never trimmed).
Resumable: finished cubes are skipped.

Usage: .venv/bin/python batch_spectra.py /path/to/raw_data inventory.csv batch_out [--only-first]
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
OFFANGLE_QC = 0.20          # QC: healthy pixel counts as off-angle if NIR plateau is >20% from the disk median
FOLD_FILL = 0.90            # folded if disk fills < 90% of its fitted circle ...
FOLD_OFF = 0.15             # ... or > 15% of healthy pixels are off-angle (provisional: check against previews)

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


def process(raw_mm, wl, W, K, edge_shrink=0.0, trim_nir=0.0):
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
    core_b = shrink(disk_b, edge_shrink)
    # leaf angle / folds: NIR-plateau brightness of each healthy pixel relative to the disk median
    healthy = core_b & ~les_b
    nir = binned[..., (wl >= NIR_PLATEAU[0]) & (wl <= NIR_PLATEAU[1])].mean(-1)
    med = np.median(nir[healthy]) if healthy.any() else np.nan
    dev = np.abs(nir / med - 1) if healthy.any() else np.zeros_like(nir)
    off_b = healthy & (dev > OFFANGLE_QC)
    trim_b = healthy & (dev > trim_nir) if trim_nir > 0 else np.zeros_like(healthy)
    use_b = core_b & ~trim_b
    px, px_h = binned[use_b], binned[use_b & ~les_b]
    snv, snvdt = snv_means(px_h, wl)
    q1, q3 = np.percentile(nir[healthy], [25, 75]) if healthy.any() else (np.nan, np.nan)
    fold = dict(circle_fill=round(circle["fill"], 4) if circle else None,
                frac_offangle=round(float(off_b.sum() / max(healthy.sum(), 1)), 4),
                nir_cv=round(float((q3 - q1) / med), 4) if healthy.any() else None,
                trimmed_px=int(trim_b.sum()) * BIN * BIN)
    fold["folded"] = bool((fold["circle_fill"] is not None and fold["circle_fill"] < FOLD_FILL)
                          or fold["frac_offangle"] > FOLD_OFF)
    nan = np.full(B, np.nan)
    up = lambda m: np.pad(np.repeat(np.repeat(m, BIN, 0), BIN, 1), ((0, L - Lb * BIN), (0, S - Sb * BIN)))
    vis = wl <= 780
    rgb_b = to_srgb(np.nan_to_num(binned[..., vis]), wl[vis]).astype(np.float32)  # true colour, binned
    rgb = np.repeat(np.repeat(rgb_b, BIN, 0), BIN, 1)
    rgb = np.pad(rgb, ((0, L - rgb.shape[0]), (0, S - rgb.shape[1]), (0, 0)))
    return dict(ndvi=ndvi, ndvi_bin=ndvi_bin, mask=up(disk_b), green=up(green_b), lesion=up(les_b), core=up(core_b),
                off=up(trim_b if trim_nir > 0 else off_b), off_bin=off_b, fold=fold, snv=snv, snvdt=snvdt,
                masks_bin=(green_b, disk_b, les_b, core_b), circle=circle, rgb=rgb, sat=sat,
                mean=np.nanmean(px, 0) if len(px) else nan, std=np.nanstd(px, 0) if len(px) else nan,
                mean_green=np.nanmean(px_h, 0) if len(px_h) else nan)


def save_preview(path, rgb, mask, title, lesion=None, core=None, off=None):
    """rgb: true-colour sRGB in [0, 1] (no stretching, so colours are comparable between cubes).
    off: off-angle (or trimmed) pixels, tinted orange."""
    s = slice(None, None, 2)
    r, m = rgb[s, s], mask[s, s]
    img = np.nan_to_num(np.clip(r, 0, 1)).copy()
    if off is not None:
        o = off[s, s]
        img[o] = 0.55 * img[o] + 0.45 * np.array([1.0, 0.5, 0.0])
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
    for d in ("cubes", "previews", "refs", "masks"):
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
            res = process(raw_mm, wl, W, K, a.edge_shrink, a.trim_nir)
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
                       circle=res["circle"], trim_nir=a.trim_nir, **res["fold"],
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
            gb, dbm, lb, cb = res["masks_bin"]  # binned resolution; upsample x BIN for full-res
            np.savez_compressed(out / "masks" / f"{key}.npz", bin=BIN, shape_bin=np.array(dbm.shape),
                                disk=np.packbits(dbm), lesion=np.packbits(lb), green=np.packbits(gb), core=np.packbits(cb),
                                offangle=np.packbits(res["off_bin"]),
                                ndvi_bin=res["ndvi_bin"].astype(np.float16))
            save_preview(out / "previews" / f"{key}.png", res["rgb"], m,
                         f"{r.folder}/{r['name']}  NDVI~{rec['ndvi_median'] or float('nan'):.2f}  lesion {100 * rec['lesion_frac']:.1f}%"
                         + ("  FOLDED" if rec["folded"] else ""),
                         lesion=res["lesion"], core=res["core"], off=res["off"])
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
    kinds = [k for k in ("mean", "std", "mean_green", "snv", "snvdt") if k in recs[0]]
    meta_cols = [k for k in recs[0] if k not in ("wavelength", "extent", "circle", *kinds)]
    meta = pd.DataFrame([{k: r[k] for k in meta_cols} for r in recs])
    for kind in kinds:
        df = pd.concat([meta[["folder", "name", "group", "cond", "rep"]],
                        pd.DataFrame([r[kind] for r in recs], columns=[f"{w:.2f}" for w in wl])], axis=1)
        df.to_csv(out / f"spectra_{kind}.csv", index=False)
    meta["low_tissue"] = meta.green_px < 0.5 * meta.groupby("folder").green_px.transform("median")  # empty well / failed scan
    meta.to_csv(out / "summary.csv", index=False)
    log(f"[collect] {len(recs)} cubes -> " + ", ".join(f"spectra_{k}.csv" for k in kinds) + ", summary.csv"
        + (f"  ({int(meta.folded.sum())} flagged folded)" if "folded" in meta else ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root"); p.add_argument("inventory"); p.add_argument("out")
    p.add_argument("--only-first", action="store_true", help="just the first cube of each folder (QC)")
    p.add_argument("--only", help='semicolon-separated "folder/name" list')
    p.add_argument("--edge-shrink", type=float, default=0.0,
                   help="erode the disk by this fraction of its inscribed radius before averaging (HyperBird uses 0.05). "
                        "Use a new output folder when changing it: finished cubes are skipped.")
    p.add_argument("--trim-nir", type=float, default=0.0,
                   help="drop healthy pixels whose NIR plateau is more than this fraction from the disk median "
                        "(folds/steep angles/double layers; e.g. 0.2). Use a new output folder when changing it.")
    main(p.parse_args())

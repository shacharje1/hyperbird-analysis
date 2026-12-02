"""Do powdery-mildew hyphae follow the leaf veins? BlackBird RGB images (~1.2 um/px), one disk x one day per call.

Maps (all at 1/2 resolution, ~2.4 um/px):
  tissue  green leaf, cut rim (60 px) and glare removed
  veins   dark green lines: Sato ridge (dark) on greenness G/(R+G+B) at 1/8 resolution, sigma 1.5-3 (~30-60 um), > VEIN_T,
          components >= 40 px long (1/8 res) -> upsampled. Minor + major veins together; 'major' = sigma 4-6 ridges.
  hyphae  white thin lines: Sato ridge (bright) on the min RGB channel, sigma 1 (~2.5 um), > HY_T, low saturation,
          not glare, in elongated components (length >= 15 px, axis ratio >= 3) -> skeleton.
Measures per image:
  dens_<zone>   hyphae skeleton px per 1000 tissue px in distance bands from the nearest vein edge:
                on vein, 0-12 um, 12-36 um, 36-72 um, > 72 um (areole interior)
  enrich_on     dens_on / dens_far   (> 1: hyphae concentrated on veins)
  orientation:  for hyphae skeleton px within 36 um of a vein (or on it), |angle between hypha and local vein direction|
                (0 = along the vein, 90 = across). mean_dang and frac_par (< 20 deg). Null: the same hyphae px vs the vein
                direction of a rotated copy of the vein field (rotated 90 deg about the image centre, angles re-measured)
                -> mean_dang_null. Random orientation gives 45 deg.
  hy_frac       hyphae skeleton px per 1000 tissue px overall
Optionally saves an overlay PNG (crop) with --png.
Usage: bb_veins_hyphae.py IMAGE.png OUT.json [--png OUT.png]
"""
import sys, json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.feature import hessian_matrix
from skimage.filters import sato
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

Image.MAX_IMAGE_PIXELS = None
UM = 2.4  # um per px at 1/2 res
VEIN_PCT, MAJ_PCT, HY_T, HY_LEN = 85, 96, 6.0, 40  # vein thresholds = per-image percentiles; hyphae >= 40 px (~100 um) long


def line_angle(img, sigma):
    """Local line direction (radians, 0..pi) from the Hessian: perpendicular to the strongest-curvature direction."""
    Hrr, Hrc, Hcc = hessian_matrix(img, sigma=sigma, order="rc", use_gaussian_derivatives=False)
    tmp = np.sqrt((Hrr - Hcc) ** 2 + 4 * Hrc ** 2)
    l1 = (Hrr + Hcc + tmp) / 2; l2 = (Hrr + Hcc - tmp) / 2
    big = np.where(np.abs(l1) >= np.abs(l2), l1, l2)  # across-line curvature
    # eigenvector of `big`: (Hrc, big - Hrr) in (r, c)
    vr, vc = Hrc, big - Hrr
    small = (np.abs(vr) + np.abs(vc)) < 1e-12
    vr = np.where(small, np.where(np.abs(Hrr) >= np.abs(Hcc), 1.0, 0.0), vr); vc = np.where(small, np.where(np.abs(Hrr) >= np.abs(Hcc), 0.0, 1.0), vc)
    across = np.arctan2(vr, vc)
    return np.mod(across + np.pi / 2, np.pi)


def dang(a, b):
    d = np.abs(a - b) % np.pi
    return np.degrees(np.minimum(d, np.pi - d))


def run(path, png=None):
    a = np.asarray(Image.open(path).convert("RGB"))
    h = a[::2, ::2].astype(np.float32)
    H, W = h.shape[:2]
    mn = h.min(2); mx = h.max(2); sat = (mx - mn) / np.maximum(mx, 1)
    # ---- tissue at 1/8 (hyphae removed first: grey opening of 5 px removes bright lines < ~12 um wide)
    f = 4
    ho = np.stack([ndimage.grey_opening(h[..., c], size=(5, 5)) for c in range(3)], -1)
    b = ho[:H // f * f, :W // f * f].reshape(H // f, f, W // f, f, 3).mean((1, 3))
    g = b[..., 1] / np.maximum(b.sum(-1), 1); G = b[..., 1] / 255
    tis8 = (b[..., 1] > b[..., 2] * 1.15) & (b[..., 1] > 30)
    tis8 = ndimage.binary_opening(ndimage.binary_fill_holes(ndimage.binary_closing(tis8, iterations=3)), iterations=2)
    L8, n8 = ndimage.label(tis8)
    if n8 == 0:
        return None
    tis8 = L8 == (np.argmax(np.bincount(L8.ravel())[1:]) + 1)
    tis8 = ndimage.binary_erosion(tis8, iterations=15)  # rim ~ 60 px at 1/2
    Gf = ndimage.gaussian_filter(np.where(tis8, G, np.median(G[tis8])), 0.7)
    gf = ndimage.gaussian_filter(np.where(tis8, g, np.median(g[tis8])), 1.0)
    # ---- veins at 1/8: minor = dark lines in green brightness; major = broad pale (low greenness) bands
    rv = sato(Gf, sigmas=[1.5, 2, 3], black_ridges=True)
    rmaj = sato(gf, sigmas=[4, 6], black_ridges=True)
    vt, mt = np.percentile(rv[tis8], VEIN_PCT), np.percentile(rmaj[tis8], MAJ_PCT)
    vein8 = ((rv > vt) | (rmaj > mt)) & tis8
    Lv = label(vein8); keep = np.zeros(Lv.max() + 1, bool)
    for q in regionprops(Lv):
        if q.axis_major_length >= 25: keep[q.label] = True
    vein8 = keep[Lv]; maj8 = (rmaj > mt) & vein8
    ang_minor = line_angle(Gf, 2.0); ang_major = line_angle(gf, 5.0)
    vang8 = np.where(maj8, ang_major, ang_minor)
    up = lambda x, order=0: ndimage.zoom(x.astype(np.float32), f, order=order)[:H, :W]
    pad = lambda x: np.pad(x, ((0, max(0, H - x.shape[0])), (0, max(0, W - x.shape[1]))), mode="edge")
    tissue = pad(up(tis8)) > 0.5; vein = pad(up(vein8)) > 0.5; major = pad(up(maj8)) > 0.5
    vang = pad(ndimage.zoom(vang8, f, order=0)[:H, :W])
    # ---- hyphae at 1/2
    glare = mx > 235
    r1 = sato(mn, sigmas=[1], black_ridges=False)
    cand = (r1 > HY_T) & (sat < 0.45) & ~ndimage.binary_dilation(glare, iterations=2) & tissue
    Lh = label(cand, connectivity=2); keep = np.zeros(Lh.max() + 1, bool)
    for q in regionprops(Lh):
        if q.axis_major_length >= HY_LEN and q.axis_major_length / max(q.axis_minor_length, 1) >= 4: keep[q.label] = True
    hy = keep[Lh]; sk = skeletonize(hy)
    hang = line_angle(mn, 1.5)
    tissue &= ~ndimage.binary_dilation(glare, iterations=4)
    # ---- distance from vein edge
    dv = ndimage.distance_transform_edt(~vein) * UM
    zones = {"on": vein, "d0_12": (~vein) & (dv <= 12), "d12_36": (dv > 12) & (dv <= 36), "d36_72": (dv > 36) & (dv <= 72), "far": dv > 72}
    out = dict(tissue_px=int(tissue.sum()), vein_frac=float((vein & tissue).sum() / max(tissue.sum(), 1)), major_frac=float((major & tissue).sum() / max(tissue.sum(), 1)),
               hy_frac=float(1000 * (sk & tissue).sum() / max(tissue.sum(), 1)))
    for k, z in zones.items():
        zz = z & tissue
        out[f"area_{k}"] = int(zz.sum()); out[f"dens_{k}"] = float(1000 * (sk & zz).sum() / max(zz.sum(), 1))
    out["enrich_on"] = out["dens_on"] / out["dens_far"] if out["dens_far"] > 0 else None
    # ---- orientation, hyphae near veins: compare with the vein direction at the nearest vein pixel
    near = sk & tissue & (dv <= 36)
    _, (ir, ic) = ndimage.distance_transform_edt(~vein, return_indices=True)
    if near.sum() >= 50:
        hv = hang[near]; vv = vang[ir[near], ic[near]]
        d = dang(hv, vv)
        out.update(n_near=int(near.sum()), mean_dang=float(d.mean()), frac_par=float((d < 20).mean()), frac_perp=float((d > 70).mean()))
        # null: same hyphae vs vein directions rotated by a random but fixed offset field (vein angle + 90 deg rotation of the field)
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(vv))
        d0 = dang(hv, vv[idx])  # shuffled pairing: keeps both angle distributions, removes the local link
        out.update(mean_dang_null=float(d0.mean()), frac_par_null=float((d0 < 20).mean()))
        # far hyphae as an internal reference: angle to the nearest vein for hyphae in the areole interior
        far = sk & tissue & (dv > 72)
        if far.sum() >= 50:
            df = dang(hang[far], vang[ir[far], ic[far]]); out.update(mean_dang_far=float(df.mean()), frac_par_far=float((df < 20).mean()))
    # hyphae angle histogram (global anisotropy check)
    hh = np.degrees(hang[sk & tissue]); out["hy_angle_hist"] = np.histogram(hh, bins=18, range=(0, 180))[0].tolist()
    vh = np.degrees(vang[vein & tissue]); out["vein_angle_hist"] = np.histogram(vh, bins=18, range=(0, 180))[0].tolist()
    if png:
        cy, cx = H // 2, W // 2; s = 700
        crop = lambda x: x[cy - s:cy + s, cx - s:cx + s]
        rgb = crop(h).astype(np.uint8).copy()
        ov = rgb.copy(); ov[crop(vein)] = (ov[crop(vein)] * 0.4 + np.array([40, 40, 220]) * 0.6).astype(np.uint8)
        mj = crop(major); ov[mj] = (ov[mj] * 0.4 + np.array([200, 0, 200]) * 0.6).astype(np.uint8)
        skd = ndimage.binary_dilation(crop(sk), iterations=1); ov[skd] = [255, 80, 0]
        Image.fromarray(np.concatenate([rgb, ov], 1)).save(png)
    return out


if __name__ == "__main__":
    png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
    r = run(sys.argv[1], png)
    json.dump(r, open(sys.argv[2], "w"))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in (r or {}).items() if "hist" not in k})

"""Register a BlackBird RGB image (~1.2 um/px) onto the HyperBird 0.5 dpi centred frame (10.6 um/px) of the same disk.
Vein maps: HyperBird = high-pass NDVI (pixel_register.vein_map); BlackBird = high-pass greenness g = G/(R+G+B) after
block-averaging to ~HyperBird resolution (veins are grey -> low greenness, same sign as low NDVI).
Search: scale (BB px per HB px) from disk size, refined on a grid; full 360 deg rotation in 4 deg steps (both mirror
states) at 4x coarser, then refine. Quality = NCC of vein maps.
Usage (module): register_bb(bb_rgb, hb_npz, reg_json) -> dict; bb_to_hb(map_bb_fullres_or_grid, reg, factor)"""
import sys, json
import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation
from skimage.transform import rotate
sys.path.insert(0, "/path/to/raw_data/sKarad_analysis")
from pixel_features import load
from pixel_register import vein_map, centred, ncc

def bb_vein(a, f):
    """a: BB RGB full-res; f: integer block size -> map at ~HB res, tissue mask."""
    h = a.astype(np.float32); H, W = (h.shape[0] // f) * f, (h.shape[1] // f) * f
    b = h[:H, :W].reshape(H // f, f, W // f, f, 3).mean((1, 3))
    g = b[..., 1] / np.maximum(b.sum(-1), 1); tissue = (b[..., 1] > b[..., 2] * 1.2) & (b[..., 1] > 30)
    tissue = ndimage.binary_opening(ndimage.binary_fill_holes(ndimage.binary_closing(tissue, iterations=3)), iterations=2)
    return g, tissue

def hp_norm(v, m, s=8, erode=6):
    med = np.median(v[m]); v = np.where(m, v, med); hp = v - ndimage.gaussian_filter(v, s)
    hp = np.where(ndimage.binary_erosion(m, iterations=erode), hp, 0)
    nz = hp != 0; return (hp - hp[nz].mean()) / (hp[nz].std() + 1e-9) * nz

def register_bb(a, hb_npz, reg0, flips=(False, True), angles=None, scale_fixed=None, scale_range=(0.97, 1.031, 0.01)):
    angles = np.arange(0, 360, 4.0) if angles is None else angles
    A, ma = load(hb_npz); ca, r = reg0["ca"], reg0["r"]
    va = centred(vein_map(A["ndvi"], ma["core"]), *ca, r)
    hb_area = ma["disk"].sum()
    f = 8; g, t = bb_vein(a, f)                       # BB at 8x (~9.7 um/px), then zoom to HB px
    # BB disk is cut at top/bottom: estimate scale from disk WIDTH (columns with tissue) vs HB disk diameter
    cols = np.where(t.mean(0) > 0.05)[0]; bb_diam = cols.max() - cols.min() + 1
    hb_diam = 2 * np.sqrt(hb_area / np.pi); s0 = hb_diam / bb_diam   # HB px per (BB/8) px
    if scale_fixed: s0 = scale_fixed   # BB magnification is fixed; width-based estimate fails when the disk is only partly in frame
    vb = hp_norm(g, t)
    sm = lambda v, sg: np.where(v != 0, ndimage.gaussian_filter(v, sg), 0)
    def moving(sc, flip):
        z = ndimage.zoom(vb, sc, order=1); c = ndimage.center_of_mass(ndimage.zoom(t.astype(float), sc, order=0) > .5)
        m = centred(z, c[0], c[1], r); return m[:, ::-1] if flip else m, c
    def score(a_, b_, ang):
        rb = rotate(b_, ang, order=1, preserve_range=True)
        sh = phase_cross_correlation(a_, rb, reference_mask=a_ != 0, moving_mask=rb != 0, overlap_ratio=0.3)[0]
        return ncc(a_, ndimage.shift(rb, sh, order=1)), sh
    a4 = sm(va, 2)[::4, ::4]; best = (-2, 0, s0, False)
    for flip in flips:
        b4 = sm(moving(s0, flip)[0], 2)[::4, ::4]
        for ang in angles:
            q = score(a4, b4, ang)[0]
            if q > best[0]: best = (q, ang, s0, flip)
    q0, ang0, _, flip = best
    a2 = sm(va, 1.2)[::2, ::2]; fine = (-2, ang0, s0)
    for sc in s0 * (np.arange(*scale_range) if scale_fixed else np.arange(0.94, 1.061, 0.02)):
        b2 = sm(moving(sc, flip)[0], 1.2)[::2, ::2]
        for ang in np.arange(ang0 - 3, ang0 + 3.1, 0.5):
            q = score(a2, b2, ang)[0]
            if q > fine[0]: fine = (q, ang, sc)
    _, ang, sc = fine; mv, cb = moving(sc, flip)
    q, sh = score(sm(va, 0.8), sm(mv, 0.8), ang)
    return dict(f=f, scale=float(sc), scale0=float(s0), angle=float(ang), flip=bool(flip), shift=[float(x) for x in sh], cb=[float(x) for x in cb],
                r=int(r), ca=[float(x) for x in ca], ncc=float(q), ncc_coarse=float(q0), bb_diam_blocks=int(bb_diam), hb_diam=float(hb_diam))

def bb_to_hb(m, reg, block):
    """m: a map on the BB grid with `block` full-res px per cell -> HB centred frame."""
    k = block / reg["f"]                                    # cells -> BB/8 px
    z = ndimage.zoom(m.astype(np.float32), k * reg["scale"], order=1)
    c = centred(z, reg["cb"][0], reg["cb"][1], reg["r"])
    if reg["flip"]: c = c[:, ::-1]
    c = rotate(c, reg["angle"], order=1, preserve_range=True)
    return ndimage.shift(c, reg["shift"], order=1)

def hb_to_bb(y, x, reg):
    """HB centred-frame (y, x) -> BB full-res pixel (y, x); inverse of bb_to_hb's chain (shift, rotate, flip, centre, zoom)."""
    r = reg["r"]; n = 2 * r
    y1, x1 = y - reg["shift"][0], x - reg["shift"][1]
    cy = cx = (n - 1) / 2; a = np.deg2rad(reg["angle"])
    # skimage.rotate(img, angle) rotates content counter-clockwise; output(p) = input(R^-1 p) -> input = R(-angle) applied about centre
    dy, dx = y1 - cy, x1 - cx
    yi = cy + dy * np.cos(a) - dx * np.sin(a) * -1 if False else cy + (dx * np.sin(a) + dy * np.cos(a))
    xi = cx + (dx * np.cos(a) - dy * np.sin(a))
    if reg["flip"]: xi = n - 1 - xi
    yz, xz = yi - r + int(reg["cb"][0]), xi - r + int(reg["cb"][1])
    return yz / reg["scale"] * reg["f"], xz / reg["scale"] * reg["f"]

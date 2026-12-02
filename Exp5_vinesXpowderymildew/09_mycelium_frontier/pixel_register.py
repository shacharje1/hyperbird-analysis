"""Register two pixel_export cubes of the same disk (different scan days) and map local spectral change.
Registration (the disk shifts, rotates a little and grows 2-7% between scans,
  possibly by different amounts along and across the scan line, so y and x scale are fitted separately; it is a punched circle, so the vein pattern is the anchor):
  high-pass NDVI (veins), centred on the disk centroid; rotation by exhaustive search (2 deg steps on a smoothed 4x
  downsampled map, translation re-fitted at every angle, refined to 0.25 deg at 2x), optional mirror flip, then sub-pixel translation by phase correlation.
  Quality = normalised cross-correlation (NCC) of the vein maps after alignment.
Local change (in the reference = earlier scan's frame):
  per-pixel SNV over 420-900 nm on both scans (removes brightness / leaf angle / sinking),
  change = SNV(later) - SNV(earlier), smoothed (Gaussian sigma px) to tolerate small misregistration,
  local change = change minus the disk's median change (what changed differently from the rest of the disk),
  magnitude = RMS of local change over 420-750 nm. Glare pixels (either scan) are excluded.
Usage (module): register(f_early, f_late) -> dict;  local_change(f_early, f_late, reg) -> dict of maps
"""
import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation
from skimage.transform import rotate

from pixel_features import load


def vein_map(ndvi, core):
    v = np.where(core, ndvi, np.nan); med = np.nanmedian(v); v = np.where(core, v, med)
    hp = v - ndimage.gaussian_filter(v, 8)
    hp = np.where(ndimage.binary_erosion(core, iterations=6), hp, 0)
    return (hp - hp[hp != 0].mean()) / (hp[hp != 0].std() + 1e-9) * (hp != 0)


def centred(img, cy, cx, r):
    pad = r + 2
    P = np.pad(img, pad)
    return P[int(cy) + pad - r:int(cy) + pad + r, int(cx) + pad - r:int(cx) + pad + r]


def ncc(a, b):
    m = (a != 0) & (b != 0)
    if m.sum() < 100:
        return -1
    x, y = a[m], b[m]; return float(((x - x.mean()) * (y - y.mean())).mean() / (x.std() * y.std() + 1e-9))


def register(fa, fb, max_angle=6.0):
    """Similarity registration of the later scan (fb) onto the earlier one (fa): scale, rotation, translation."""
    A, ma = load(fa); B, mb = load(fb)
    ca = ndimage.center_of_mass(ma["core"]); cb = ndimage.center_of_mass(mb["core"])
    s0 = float(np.sqrt(ma["disk"].sum() / mb["disk"].sum()))  # disks grow / magnification drifts between scans
    r = int(max(ma["core"].shape) / 2) + 10
    va = centred(vein_map(A["ndvi"], ma["core"]), *ca, r)
    vbn = vein_map(B["ndvi"], mb["core"])
    sm = lambda v, sg: np.where(v != 0, ndimage.gaussian_filter(v, sg), 0)

    def moving(scale):
        sy, sx = scale
        z = ndimage.zoom(vbn, (sy, sx), order=1)
        return centred(z, cb[0] * sy, cb[1] * sx, r)

    def score(a, b, ang):
        rb_ = rotate(b, ang, order=1, preserve_range=True)
        sh = phase_cross_correlation(a, rb_, reference_mask=a != 0, moving_mask=rb_ != 0, overlap_ratio=0.5)[0]
        return ncc(a, ndimage.shift(rb_, sh, order=1)), sh

    a4 = sm(va, 2)[::4, ::4]
    best = (-2, 0.0, (s0, s0))
    grid = s0 * np.arange(0.93, 1.071, 0.02)
    for sc in [(sy, sx) for sy in grid for sx in grid]:
        b4 = sm(moving(sc), 2)[::4, ::4]
        for ang in np.arange(-max_angle, max_angle + 0.1, 1.0):
            q = score(a4, b4, ang)[0]
            if q > best[0]:
                best = (q, ang, sc)
    _, ang0, sc0 = best
    a2 = sm(va, 1.2)[::2, ::2]
    fine = (-2, ang0, sc0)
    for sc in [(sc0[0] * fy, sc0[1] * fx) for fy in (0.99, 1.0, 1.01) for fx in (0.99, 1.0, 1.01)]:
        b2 = sm(moving(sc), 1.2)[::2, ::2]
        for ang in np.arange(ang0 - 1.0, ang0 + 1.1, 0.25):
            q = score(a2, b2, ang)[0]
            if q > fine[0]:
                fine = (q, ang, sc)
    _, ang, sc = fine
    s_full, sh = score(sm(va, 0.8), sm(moving(sc), 0.8), ang)
    return dict(angle=float(ang), scale=(float(sc[0]), float(sc[1])), scale0=s0, flip=False, shift=tuple(float(x) for x in sh), ncc=float(s_full),
                ncc_coarse=float(best[0]), ca=ca, cb=cb, r=r)


def warp(img, reg, order=1):
    """Bring a later-scan 2-D map into the earlier scan's centred frame."""
    sy, sx = reg.get("scale", (1.0, 1.0))
    z = ndimage.zoom(img, (sy, sx), order=order)
    c = centred(z, reg["cb"][0] * sy, reg["cb"][1] * sx, reg["r"])
    if reg["flip"]:
        c = c[:, ::-1]
    c = rotate(c, reg["angle"], order=order, preserve_range=True)
    return ndimage.shift(c, reg["shift"], order=order)


def snv(R, nm):
    s = (nm >= 420) & (nm <= 900)
    return (R - R[..., s].mean(-1, keepdims=True)) / (R[..., s].std(-1, keepdims=True) + 1e-6)


def glare(feat, core):
    return (feat["vis"] > np.percentile(feat["vis"][core], 50) * 1.8) & core


def local_change(fa, fb, reg, sigma=3):
    za, zb = np.load(fa), np.load(fb); nm = za["band_nm"].astype(float)
    A, ma = load(fa); B, mb = load(fb)
    Ra = snv(za["R"].astype(np.float32), nm); Rb = snv(zb["R"].astype(np.float32), nm)
    Ra = np.stack([centred(Ra[..., k], *reg["ca"], reg["r"]) for k in range(len(nm))], -1)
    Rb = np.stack([warp(Rb[..., k], reg) for k in range(len(nm))], -1)
    core = centred(ma["core"].astype(float), *reg["ca"], reg["r"]) > 0.5
    coreb = warp(mb["core"].astype(float), reg, order=0) > 0.5
    ga = centred(glare(A, ma["core"]).astype(float), *reg["ca"], reg["r"]) > 0.5
    gb = warp(glare(B, mb["core"]).astype(float), reg, order=0) > 0.5
    ok = ndimage.binary_erosion(core & coreb, iterations=4) & ~ndimage.binary_dilation(ga | gb, iterations=2)
    D = Rb - Ra
    w = ndimage.gaussian_filter(ok.astype(float), sigma)
    Ds = np.stack([ndimage.gaussian_filter(np.where(ok, D[..., k], 0), sigma) / np.maximum(w, 1e-3) for k in range(len(nm))], -1)
    med = np.median(Ds[ok], 0)
    L = Ds - med
    vis = nm <= 750
    mag = np.sqrt((L[..., vis] ** 2).mean(-1))
    return dict(ok=ok, change=Ds, local=L, mag=np.where(ok, mag, np.nan), median_change=med, nm=nm,
                ra=Ra, rb=Rb)

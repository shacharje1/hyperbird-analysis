"""Exp5 variant of bb_register.register_bb: same vein maps and same output dict (works with bb_register.bb_to_hb), but
the translation is searched only within +-MAXSH HB px of the disk centre (masked normalised cross-correlation map), and the
scale is searched in the coarse stage too (0.84-0.95 HB px per BB/8 px). Mirrored, angle within +-10 deg."""
import numpy as np
from scipy import ndimage
from skimage.transform import rotate
from skimage.registration._masked_phase_cross_correlation import cross_correlate_masked
from pixel_features import load
from pixel_register import vein_map, centred, ncc
from bb_register import bb_vein, hp_norm
MAXSH = 160
def best_shift(a, b, lim):
    cc = cross_correlate_masked(b, a, b != 0, a != 0, mode="same", overlap_ratio=0.3)
    cy, cx = np.array(cc.shape) // 2; w = cc[cy - lim:cy + lim + 1, cx - lim:cx + lim + 1]
    i = np.unravel_index(np.argmax(w), w.shape); return float(w[i]), np.array([lim - i[0], lim - i[1]], float)
def register_bb2(im, hb_npz, r0, scales=np.arange(0.84, 0.951, 0.01), angles=np.arange(-10, 10.1, 1.0)):
    A, ma = load(hb_npz); ca, r = r0["ca"], r0["r"]
    va = centred(vein_map(A["ndvi"], ma["core"]), *ca, r)
    f = 8; g, t = bb_vein(im, f); vb = hp_norm(g, t)
    sm = lambda v, sg: np.where(v != 0, ndimage.gaussian_filter(v, sg), 0)
    def moving(sc):
        z = ndimage.zoom(vb, sc, order=1); c = ndimage.center_of_mass(ndimage.zoom(t.astype(float), sc, order=0) > .5)
        return centred(z, c[0], c[1], r)[:, ::-1], c
    def search(lev, sg, scs, angs):
        a_ = sm(va, sg)[::lev, ::lev]; best = (-2,)
        for sc in scs:
            b_ = sm(moving(sc)[0], sg)[::lev, ::lev]
            for ang in angs:
                rb = rotate(b_, ang, order=1, preserve_range=True)
                q, sh = best_shift(a_, rb, MAXSH // lev)
                if q > best[0]: best = (q, sc, ang, sh * lev)
        return best
    q0, sc0, ang0, _ = search(4, 2, scales, angles)
    q1, sc, ang, sh = search(2, 1.2, sc0 + np.arange(-0.01, 0.0101, 0.005), np.arange(ang0 - 1, ang0 + 1.01, 0.5))
    mv, cb = moving(sc); rb = rotate(sm(mv, 0.8), ang, order=1, preserve_range=True)
    qf, shf = best_shift(sm(va, 0.8), rb, int(max(abs(sh)) + 6))
    q = ncc(sm(va, 0.8), ndimage.shift(rb, shf, order=1))
    return dict(f=f, scale=float(sc), angle=float(ang), flip=True, shift=[float(x) for x in shf], cb=[float(x) for x in cb], r=int(r),
                ca=[float(x) for x in ca], ncc=float(q), ncc_coarse=float(q0), ncc_mid=float(q1))

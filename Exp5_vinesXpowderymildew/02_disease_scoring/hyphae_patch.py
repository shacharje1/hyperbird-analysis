"""Patch classifier for powdery-mildew mycelium on BlackBird RGB images (~1.2 um/px).
Work at 1/2 res; patches P x P (P=64 -> ~150 um). Per-patch features from: min channel (whiteness), saturation,
brightness, Sato ridges (sigma 1, 2, 4) on min channel, very-bright (glare) fraction, local texture.
Training: user-labelled crops (label sheet A + time-course rows). Grouped CV by crop."""
import numpy as np
from scipy import ndimage
from skimage.filters import sato
P = 64
def maps(a):
    h = a[::2, ::2].astype(np.float32); mn = h.min(2); mx = h.max(2); sat = (mx - mn) / np.maximum(mx, 1)
    r1 = sato(mn, sigmas=[1], black_ridges=False); r2 = sato(mn, sigmas=[2], black_ridges=False); r4 = sato(mn, sigmas=[4], black_ridges=False)
    lap = np.abs(ndimage.gaussian_laplace(mn, 1.0))
    glare = mx > 235
    # continuous thin lines: low-saturation ridge pixels away from glare, in long elongated components
    from skimage.measure import label, regionprops
    from skimage.morphology import skeletonize
    rid = (r1 > 6) & (sat < 0.45) & ~ndimage.binary_dilation(glare, iterations=2)
    L = label(rid, connectivity=2); keep = np.zeros(L.max() + 1, bool)
    for q in regionprops(L):
        if q.axis_major_length >= 20 and q.axis_major_length / max(q.axis_minor_length, 1) >= 4: keep[q.label] = True
    longl = keep[L]; skel = skeletonize(longl)
    # small bright dots (glare / droplets): local maxima of brightness above surroundings
    dots = (mx > ndimage.maximum_filter(mx, 5) - 1e-3) & (mx - ndimage.uniform_filter(mx, 9) > 25)
    return dict(mn=mn, mx=mx, sat=sat, r1=r1, r2=r2, r4=r4, lap=lap, glare=glare.astype(np.float32), wl=((sat < 0.35) & (mn > 90)).astype(np.float32),
                longl=longl.astype(np.float32), skel=skel.astype(np.float32), dots=dots.astype(np.float32), comp=np.where(keep[L], L, 0))
def feats(M, y0, x0):
    f = []
    for k in ("mn", "sat", "r1", "r2", "r4", "lap"):
        v = M[k][y0:y0 + P, x0:x0 + P].ravel(); f += list(np.percentile(v, [10, 50, 90, 99])) + [v.std()]
    for k in ("glare", "wl"):
        f.append(M[k][y0:y0 + P, x0:x0 + P].mean())
    # ridge pixels that are NOT glare: thin low-saturation lines
    rr = M["r1"][y0:y0 + P, x0:x0 + P]; s = M["sat"][y0:y0 + P, x0:x0 + P]; g = M["glare"][y0:y0 + P, x0:x0 + P]
    f.append(((rr > 8) & (s < 0.4) & (g == 0)).mean())
    for k in ("longl", "skel", "dots"):
        f.append(M[k][y0:y0 + P, x0:x0 + P].mean())
    f.append(len(np.unique(M["comp"][y0:y0 + P, x0:x0 + P])) - 1)
    f.append(M["skel"][y0:y0 + P, x0:x0 + P].sum() / (1 + M["dots"][y0:y0 + P, x0:x0 + P].sum()))
    return np.array(f, np.float32)
def grid(M):
    H, W = M["mn"].shape
    return [(y, x) for y in range(0, H - P + 1, P) for x in range(0, W - P + 1, P)]

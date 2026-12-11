"""Vein mask for pixel-level work on full-resolution NDVI maps (HyperBird pixel cubes, about 10.6 um per pixel).

Veins are local dips in NDVI. The dip is measured with a black top-hat (closing minus image) at two scales:
  fine    gaussian sigma 1, top-hat size 9    (thin veins)
  coarse  gaussian sigma 3, top-hat size 41   (main veins)

Filter levels
  "all"   fine dip > 0.04 OR coarse dip > 0.05, dilated 1 px. This is valid_mask() of
          powdery-mildew-detection-hyperspectral. On Exp4/Exp5 grapevine disks it flagged 64-83 % of the disk core
          and removed 87-94 % of the pixels in the rings next to colonies: too wide for work close to hyphae.
  "main"  coarse dip > 0.15, no dilation: main veins only. Chosen on 10 Dec 2026 after a picture check against
          BlackBird; it roughly doubled the number of colonies with ring values.
  "none"  no vein mask.

from vein_pixel_mask import vein_mask;  veins = vein_mask(ndvi, core, level="main")
Command line (share of the core flagged at each level, for .npy NDVI and core arrays):
  vein_pixel_mask.py NDVI.npy CORE.npy
"""
import sys
import numpy as np
from scipy import ndimage

LEVELS = {"all": dict(fine=0.04, coarse=0.05, dilate=1), "main": dict(fine=None, coarse=0.15, dilate=0), "none": None}


def vein_mask(ndvi, core, level="main", fine=None, coarse=None, dilate=None):
    """Boolean vein mask. level sets the defaults; fine / coarse / dilate override them (fine=None switches it off)."""
    if LEVELS[level] is None and fine is None and coarse is None:
        return np.zeros(core.shape, bool)
    s = dict(LEVELS[level] or dict(fine=None, coarse=None, dilate=0))
    if fine is not None: s["fine"] = fine
    if coarse is not None: s["coarse"] = coarse
    if dilate is not None: s["dilate"] = dilate
    nd = np.where(core, ndvi, np.nanmedian(ndvi[core]))
    v = np.zeros(core.shape, bool)
    if s["fine"] is not None:
        v |= ndimage.black_tophat(ndimage.gaussian_filter(nd, 1), size=9) > s["fine"]
    if s["coarse"] is not None:
        v |= ndimage.black_tophat(ndimage.gaussian_filter(nd, 3), size=41) > s["coarse"]
    if s["dilate"]:
        v = ndimage.binary_dilation(v, iterations=s["dilate"])
    return v & core


if __name__ == "__main__":
    nd, core = np.load(sys.argv[1]), np.load(sys.argv[2]).astype(bool)
    for lv in LEVELS:
        print(f"{lv:5s} {100 * vein_mask(nd, core, lv).sum() / core.sum():5.1f} % of the core flagged as vein")

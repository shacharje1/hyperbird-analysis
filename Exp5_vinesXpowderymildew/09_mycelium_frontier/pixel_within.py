"""Within-leaf heterogeneity at each scan: local spots that differ from the rest of the same disk.
For every exported cube (pixel_export.py), on disk-core pixels that are not glare and not veins:
  per-pixel indices: flat = R455/R555 (powdery mildew coating), ARI = 1/R555 - 1/R705 (anthocyanins),
  PRI = (R535-R575)/(R535+R575) (xanthophyll / stress), NDVI, CIgreen = R805/R555 - 1 (chlorophyll),
  PSRI = (R675-R505)/R755 (senescence), and the SNV spectral anomaly = RMS (420-750 nm) of the pixel's SNV spectrum
  minus the disk's median SNV spectrum.
  Major and minor veins (two-scale NDVI black top-hat), glare and a 12-px edge rim are excluded.
  Each map is smoothed (Gaussian sigma 2 px, ~4 full-res px) and expressed as a within-disk robust z
  (median, 1.4826 x MAD of that disk) after removing the large-scale trend (Gaussian 40 px), so overall shifts
  and lighting gradients of the whole disk do not count, only local departures.
  Spots = connected regions with z > +3 (up) or < -3 (down) of at least MIN_PX pixels.
Per disk and index: fraction of area in up / down spots, number of spots, median spot size, and the robust
spread (MAD) itself. Per cube results are cached (OUT_DIR/cache/*.json); small z maps saved for figures.
Usage: pixel_within.py PIXEL_DIR OUT_DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from pixel_features import load
from pixel_register import snv

MIN_PX = 20
EDGE = 12     # px eroded from the disk core (cut-edge rim)
TREND = 40    # px Gaussian: large-scale trend removed (lighting gradient); 'local' = vs tissue within ~1 mm
Z = 3.0


def index_maps(R, nm):
    b = lambda x: R[..., np.argmin(abs(nm - x))]
    e = 1e-4
    return dict(flat=b(455) / np.maximum(b(555), e), ARI=1 / np.maximum(b(555), e) - 1 / np.maximum(b(705), e),
                PRI=(b(535) - b(575)) / np.maximum(b(535) + b(575), e), NDVI=(b(805) - b(675)) / np.maximum(b(805) + b(675), e),
                CIgreen=b(805) / np.maximum(b(555), e) - 1, PSRI=(b(675) - b(505)) / np.maximum(b(755), e))


def one(f, outdir):
    z = np.load(f); R = z["R"].astype(np.float32); nm = z["band_nm"].astype(float)
    feat, m = load(f); core = m["core"]
    glare = (feat["vis"] > np.percentile(feat["vis"][core], 50) * 1.8) & core
    nd = np.where(core, feat["ndvi"], np.nanmedian(feat["ndvi"][core]))
    g1 = ndimage.gaussian_filter(nd, 1)
    vein = (ndimage.black_tophat(g1, size=9) > 0.04) | (ndimage.black_tophat(ndimage.gaussian_filter(nd, 3), size=41) > 0.05)
    vein = ndimage.binary_dilation(vein, iterations=1)
    ok = ndimage.binary_erosion(core, iterations=EDGE) & ~ndimage.binary_dilation(glare, iterations=2) & ~vein
    w = ndimage.gaussian_filter(ok.astype(float), 2)
    maps = index_maps(R, nm)
    S = snv(R, nm); vis = nm <= 750
    med = np.median(S[ok], 0)
    maps["SNVanom"] = np.sqrt(((S[..., vis] - med[vis]) ** 2).mean(-1))
    rec = dict(file=f.name, ok_px=int(ok.sum()), glare_frac=float(glare.sum() / core.sum()), vein_frac=float((vein & core).sum() / core.sum()))
    small = {}
    for k, v in maps.items():
        v = np.where(ok, v, 0); vs = ndimage.gaussian_filter(v, 2) / np.maximum(w, 1e-3)
        bg = ndimage.gaussian_filter(np.where(ok, vs, 0), TREND) / np.maximum(ndimage.gaussian_filter(ok.astype(float), TREND), 1e-3)
        vs = vs - bg  # local = relative to the surrounding tissue (removes lighting gradients across the disk)
        x = vs[ok]; mdn = np.median(x); mad = 1.4826 * np.median(np.abs(x - mdn)) + 1e-9
        zz = np.where(ok, (vs - mdn) / mad, 0)
        rec[f"{k}_median"] = float(mdn); rec[f"{k}_mad"] = float(mad)
        for sgn, lab in ((1, "up"), (-1, "down")):
            L, n = ndimage.label((sgn * zz > Z) & ok)
            sizes = np.bincount(L.ravel())[1:] if n else np.array([])
            keep = sizes[sizes >= MIN_PX]
            rec[f"{k}_{lab}_frac"] = float(keep.sum() / ok.sum()); rec[f"{k}_{lab}_n"] = int(len(keep))
            rec[f"{k}_{lab}_size_med"] = float(np.median(keep)) if len(keep) else 0.0
        small[k] = zz[::4, ::4].astype(np.float16)
    np.savez_compressed(outdir / "maps" / f.name, ok=ok[::4, ::4], **small)
    return rec


def main(a):
    out = Path(a.outdir); (out / "cache").mkdir(parents=True, exist_ok=True); (out / "maps").mkdir(exist_ok=True)
    rows = []
    for f in sorted(Path(a.pixel_dir).glob("sKarad*.npz")):
        c = out / "cache" / (f.stem + ".json")
        if c.exists():
            rows.append(json.loads(c.read_text())); continue
        try:
            rec = one(f, out)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {f.name}: {e!r}", flush=True); continue
        c.write_text(json.dumps(rec)); rows.append(rec); print(f.name, flush=True)
    d = pd.DataFrame(rows)
    d["disk"] = d.file.str.split("__").str[-1].str.replace(".npz", "", regex=False).str.split("_", n=1).str[1].str.replace("sKarad_", "", regex=False)
    d["t"] = d.file.str.extract(r"_(\d+)dpi")[0].astype(float).replace({0.0: 0.5})
    d.to_csv(out / "within_leaf.csv", index=False)
    print(d.groupby("t").size().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pixel_dir"); p.add_argument("outdir")
    main(p.parse_args())

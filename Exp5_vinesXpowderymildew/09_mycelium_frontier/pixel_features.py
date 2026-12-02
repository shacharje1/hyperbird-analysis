"""Pixel-level features per disk from pixel_export.py cubes, aimed at whitish mycelium patches.
Per pixel (2x2 binned, 10-nm bands, disk core = edge-shrunk disk from the batch run):
  blue  = R455            whiteness / powder raises blue reflectance
  flat  = R455 / R555     a white coating flattens the visible spectrum (green leaf: low ratio)
  ndvi  = (R805 - R675) / (R805 + R675)
  vis   = mean R 420-700
Thresholds are fixed once from the 0.5 dpi cubes (pooled pixels, before infection develops): T95 and T99 per feature.
Per disk: median / p90 / p99 of each feature; fraction of core pixels above T95 and T99; 'patch' fraction =
pixels above T95 in BOTH blue and flat, after an opening of radius OPEN px that removes thin lines (veins, hairs);
also the patch fraction among pixels that are not veins (veins = local NDVI minimum, black top-hat).
Glare-robust features: glare = core pixels with mean visible > 1.8 x the disk median; *_p50_noglare / *_p25_noglare\nare medians / 25th percentiles without them; flat_localSD_p50 = median 5-px local SD of R455/R555 (texture).\nUsage: pixel_features.py PIXEL_DIR OUT.csv [--open 3]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

F = ("blue", "flat", "ndvi", "vis")


def load(f):
    z = np.load(f); H, W = z["shape"]; R = z["R"].astype(np.float32); nm = z["band_nm"]
    m = {k: np.unpackbits(z[k])[:H * W].reshape(H, W).astype(bool) for k in ("disk", "core", "lesion", "green")}
    b = lambda x: R[..., np.argmin(abs(nm - x))]
    feat = dict(blue=b(455), flat=b(455) / np.maximum(b(555), 1e-4), ndvi=(b(805) - b(675)) / np.maximum(b(805) + b(675), 1e-4),
                vis=R[..., nm < 700].mean(-1))
    return feat, m


def disk_id(f):
    name = f.stem.split("__")[-1]; folder = f.stem.split("__")[0]
    return folder, name


def main(a):
    files = sorted(Path(a.pixel_dir).glob("sKarad*.npz"))
    base = [f for f in files if "_0dpi" in f.stem]
    if not base:
        raise SystemExit("need 0.5 dpi cubes to fix thresholds")
    pool = {k: [] for k in F}
    rng = np.random.default_rng(0)
    for f in base:
        feat, m = load(f)
        for k in F:
            v = feat[k][m["core"]]; pool[k].append(rng.choice(v, min(len(v), 20000), replace=False))
    T = {k: np.percentile(np.concatenate(pool[k]), [95, 99]) for k in F}
    pd.DataFrame(T, index=["T95", "T99"]).to_csv(Path(a.out).with_name("pixel_thresholds.csv"))
    se = ndimage.generate_binary_structure(2, 1)
    rows = []
    for f in files:
        feat, m = load(f); core = m["core"]; folder, name = disk_id(f)
        rec = dict(folder=folder, name=name, core_px=int(core.sum()))
        for k in F:
            v = feat[k][core]
            rec.update({f"{k}_p50": np.median(v), f"{k}_p90": np.percentile(v, 90), f"{k}_p99": np.percentile(v, 99),
                        f"{k}_gt95": np.mean(v > T[k][0]), f"{k}_gt99": np.mean(v > T[k][1])})
        bright = (feat["blue"] > T["blue"][0]) & (feat["flat"] > T["flat"][0]) & core
        patch = ndimage.binary_opening(bright, structure=se, iterations=a.open)
        nd = np.where(core, feat["ndvi"], np.nanmedian(feat["ndvi"][core]))
        vein = ndimage.black_tophat(ndimage.gaussian_filter(nd, 1), size=9) > 0.04
        rec.update(patch_frac=patch.sum() / core.sum(), bright_frac=bright.sum() / core.sum(),
                   patch_frac_nonvein=(patch & ~vein).sum() / max((core & ~vein).sum(), 1), vein_frac=(vein & core).sum() / core.sum(),
                   n_patches=int(ndimage.label(patch)[1]))
        # glare-robust: specular pixels = bright in all visible bands AND flat (near-white highlights)
        spec = (feat["vis"] > np.percentile(feat["vis"][core], 50) * 1.8) & core
        ok = core & ~spec
        rec.update(glare_frac=spec.sum() / core.sum())
        for k in F:
            rec[f"{k}_p50_noglare"] = np.median(feat[k][ok]) if ok.any() else np.nan
            rec[f"{k}_p25_noglare"] = np.percentile(feat[k][ok], 25) if ok.any() else np.nan
        # texture: local SD of flatness (5 px) median over non-glare core
        fl = np.where(core, feat["flat"], np.nanmedian(feat["flat"][core]))
        loc_sd = np.sqrt(np.maximum(ndimage.uniform_filter(fl ** 2, 5) - ndimage.uniform_filter(fl, 5) ** 2, 0))
        rec["flat_localSD_p50"] = np.median(loc_sd[ok]) if ok.any() else np.nan
        rows.append(rec); print(name, folder.split("_")[-1], f"patch {rec['patch_frac']:.3f}", flush=True)
    out = pd.DataFrame(rows)
    out["disk"] = out.name.str.split("_", n=1).str[1].str.replace("sKarad_", "", regex=False)
    out["t"] = out.folder.str.extract(r"_(\d+)dpi")[0].astype(float).replace({0.0: 0.5})
    out.to_csv(a.out, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pixel_dir"); p.add_argument("out"); p.add_argument("--open", type=int, default=3)
    main(p.parse_args())

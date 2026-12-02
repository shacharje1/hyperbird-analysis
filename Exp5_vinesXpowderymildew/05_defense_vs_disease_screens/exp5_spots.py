"""Exp5: localized low-NDVI spots inside each disk, from the pixel-pass masks (batch_v1/masks/*.npz, binned NDVI maps).

Per disk and scan day, inside the disk eroded by 8 % of its radius (cut edge removed):
  spot_frac   fraction of pixels with NDVI < disk median - 0.10
  n_spots     number of separate spots of 2-150 binned pixels (small, discrete: what scattered cell death would give)
  small_frac  area fraction in those small spots
  big_frac    area fraction in patches > 150 binned pixels
  ndvi_p05gap disk median NDVI - 5th percentile (depth of the dark tail)
Usage: exp5_spots.py BATCH_DIR DISK_MEASURES.csv INDICES.csv OUTDIR
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage

warnings.filterwarnings("ignore")
B, meas, ix, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(ix, dtype={"cond": str}).drop_duplicates(["id", "dpi"])
rows = []
for _, r in d.iterrows():
    f = B / "masks" / f"{r.folder.replace('/', '__')}__{r['name']}.npz"
    if not f.exists():
        continue
    z = np.load(f); sh = tuple(z["shape_bin"]); n = sh[0] * sh[1]
    disk = np.unpackbits(z["disk"])[:n].reshape(sh).astype(bool); nd = z["ndvi_bin"].astype(np.float32)
    if disk.sum() < 500:
        continue
    rad = np.sqrt(disk.sum() / np.pi); core = ndimage.binary_erosion(disk, iterations=max(1, int(0.08 * rad)))
    v = nd[core]; med = np.nanmedian(v)
    low = core & (nd < med - 0.10)
    lab, k = ndimage.label(low); sz = ndimage.sum(low, lab, range(1, k + 1)) if k else np.array([])
    small = (sz >= 2) & (sz <= 150)
    rows.append(dict(id=r.id, dpi=r.dpi, core_px=int(core.sum()), ndvi_med=med, spot_frac=low.sum() / core.sum(), n_spots=int(small.sum()),
                     spots_per_1000px=1000 * small.sum() / core.sum(), small_frac=sz[small].sum() / core.sum(), big_frac=sz[sz > 150].sum() / core.sum(),
                     ndvi_p05gap=med - np.nanpercentile(v, 5), ndvi_iqr=np.subtract(*np.nanpercentile(v, [75, 25]))))
S = pd.DataFrame(rows); S.to_csv(out / "spots_by_disk_day.csv", index=False); print(len(S), "disk-days; median core px", S.core_px.median())

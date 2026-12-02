"""Fast route: build our batch CSVs from HyperBird's own processed outputs (no cube is re-read).

For every sample in INVENTORY (white/black skipped) reads <dataset>/processed/<sample>/<sample>_roi_stats.csv
(and <sample>_masks.npy for the ROI area), and writes OUT/ in the same format batch_spectra.py writes, so
compute_indices.py, stats_by_treatment.py, pca_plsda.py etc. run unchanged:
  spectra_mean.csv  ROI mean reflectance, 400-900 nm (HyperBird bands)
  spectra_std.csv   ROI SD
  summary.csv       folder, name, tissue_px (ROI area), low_tissue (< 0.5 x folder median), hb_max_refl,
                    hb_clipped_bands (bands at HyperBird's 1.0 clip), source='hyperbird'
Run hb_compare.py first on several cubes: only use this route if the reuse check passed.
What this route does NOT give (needs batch_spectra.py pixel pass): healthy-only spectra (lesion split),
per-pixel SNV, fold/off-angle QC, uncapped reflectance, black light-leak filtering.

Usage: hb_spectra.py DRIVE_ROOT inventory.csv OUT [--wl-min 400 --wl-max 900]
Read-only on the drive.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from hb_compare import read_roi_stats


def main(a):
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(a.inventory)
    inv = inv[~inv["name"].str.contains("white|black", case=False)]
    means, stds, summ, missing = [], [], [], []
    wl_keep = None
    for _, r in inv.iterrows():
        ds = Path(r.folder).parent if Path(r.folder).name == "raw" else Path(r.folder)
        pdir = root / ds / "processed" / r["name"]
        csv = pdir / f"{r['name']}_roi_stats.csv"
        if not csv.exists():
            missing.append(f"{r.folder}/{r['name']}")
            continue
        wl, m, s = read_roi_stats(csv)
        keep = (wl >= a.wl_min) & (wl <= a.wl_max)
        if wl_keep is None:
            wl_keep = wl[keep]
        elif len(wl_keep) != keep.sum() or not np.allclose(wl_keep, wl[keep]):
            raise SystemExit(f"band set differs in {csv}")
        meta = dict(folder=r.folder, name=r["name"], group=r.get("group"), cond=r.get("cond"), rep=r.get("rep"))
        means.append({**meta, **dict(zip([f"{w:.2f}" for w in wl_keep], m[keep]))})
        stds.append({**meta, **dict(zip([f"{w:.2f}" for w in wl_keep], s[keep]))})
        mnp = pdir / f"{r['name']}_masks.npy"
        area = int(np.load(mnp).reshape(-1, *np.load(mnp, mmap_mode="r").shape[-2:]).any(0).sum()) if mnp.exists() else np.nan
        summ.append(dict(folder=r.folder, name=r["name"], tissue_px=area, hb_max_refl=float(m.max()),
                         hb_clipped_bands=int((m >= 0.999).sum()), source="hyperbird"))
    sm = pd.DataFrame(summ)
    sm["hb_rel_area"] = sm.tissue_px / sm.groupby("folder").tissue_px.transform("median")
    # HyperBird's centre-click segmentation can lock onto the midrib or a speck (sKarad: 50/324 cubes);
    # anything well below the folder's typical disk area is a failed ROI, not a small disk.
    sm["hb_seg_fail"] = sm.hb_rel_area < a.min_rel_area
    sm["low_tissue"] = sm.hb_seg_fail  # downstream scripts drop low_tissue rows
    pd.DataFrame(means).to_csv(out / "spectra_mean.csv", index=False)
    pd.DataFrame(stds).to_csv(out / "spectra_std.csv", index=False)
    sm.to_csv(out / "summary.csv", index=False)
    print(f"{len(sm)} samples from HyperBird -> {out}  ({len(wl_keep)} bands {wl_keep[0]:.1f}-{wl_keep[-1]:.1f} nm); "
          f"SEGMENTATION FAILED {int(sm.hb_seg_fail.sum())} ({sm[sm.hb_seg_fail].name.nunique()} disks); clipped {int((sm.hb_clipped_bands > 0).sum())}; missing {len(missing)}")
    for x in missing:
        print("  missing:", x)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root"); p.add_argument("inventory"); p.add_argument("out")
    p.add_argument("--wl-min", type=float, default=400.0); p.add_argument("--wl-max", type=float, default=900.0)
    p.add_argument("--min-rel-area", type=float, default=0.8, help="ROI area below this x folder median = failed segmentation")
    main(p.parse_args())

"""Hybrid spectra: HyperBird's ROI spectra where its segmentation worked, our pixel pipeline for the cubes where it failed.
Our rows are rescaled per band to HyperBird's level (median HB/ours ratio over the cubes both pipelines processed),
so disks that mix the two sources over time do not pick up a pipeline offset.
Validated on sKarad (Nov 2026) against the full pixel run: 88% same TS-like category (kappa 0.84), 16/16 strong calls kept,
0 firm-side flips, disease-score rank r 0.98-1.00.
Inputs: hb_spectra.py output (spectra_mean.csv, summary.csv with hb_seg_fail) and a batch_spectra.py run that covers at
least the failed cubes AND some passing cubes (for the ratio; the 6-cube QC pass is enough, more is better).
Usage: hb_hybrid.py HB_OUT OUR_BATCH OUTDIR      -> OUTDIR/spectra_mean.csv, summary.csv (source column), hb_over_ours_ratio.csv
List the failed cubes for the pixel pass:  hb_hybrid.py HB_OUT --list-failed   (prints the --only string for batch_spectra.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

K = ["folder", "name"]
hb = Path(sys.argv[1])
hs, hm = pd.read_csv(hb / "summary.csv"), pd.read_csv(hb / "spectra_mean.csv")
fail = hs[hs.hb_seg_fail.astype(bool)][K]
if sys.argv[2] == "--list-failed":
    print(";".join(f"{f}/{n}" for f, n in fail.to_numpy()))
    sys.exit()
ob, out = Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
os_, om = pd.read_csv(ob / "summary.csv"), pd.read_csv(ob / "spectra_mean.csv")
wh, wo = list(hm.columns[5:]), list(om.columns[5:])
assert len(wh) == len(wo) and np.abs(np.array(wh, float) - np.array(wo, float)).max() < 0.05, "band grids differ"
om = om.rename(columns=dict(zip(wo, wh)))
fset = set(map(tuple, fail.to_numpy()))
isf = lambda df: np.array([tuple(x) in fset for x in df[K].to_numpy()])
missing = fset - set(map(tuple, om[K].to_numpy()))
assert not missing, f"{len(missing)} failed cubes have no pixel-pass spectra, e.g. {sorted(missing)[:3]}"
both = hm[~isf(hm)].merge(om[K], on=K)[K]
assert len(both) >= 6, "need at least 6 cubes processed by both pipelines for the ratio"
A = both.merge(hm, on=K)[wh].to_numpy(float); B = both.merge(om, on=K)[wh].to_numpy(float)
ratio = np.median(A / B, axis=0)
ours = om[isf(om)].copy(); ours[wh] = ours[wh].to_numpy(float) * ratio
m = pd.concat([hm[~isf(hm)], ours[hm.columns]]).sort_values(K)
s = hs.copy(); s["source"] = np.where(isf(s), "ours", "hyperbird"); s["low_tissue"] = False
extra = [c for c in ("folded", "circle_fill", "frac_offangle", "saturated_px", "lesion_frac") if c in os_]
s = s.merge(os_[K + extra], on=K, how="left").sort_values(K)
m.to_csv(out / "spectra_mean.csv", index=False); s.to_csv(out / "summary.csv", index=False)
pd.Series(ratio, index=wh).to_csv(out / "hb_over_ours_ratio.csv", header=["ratio"])
print(f"{len(m)} cubes: {int((s.source == 'hyperbird').sum())} HyperBird, {int((s.source == 'ours').sum())} ours "
      f"(rescaled; ratio {ratio.min():.3f}-{ratio.max():.3f} from {len(both)} shared cubes)")

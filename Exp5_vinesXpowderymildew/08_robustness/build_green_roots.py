"""Lesion-free inputs for the vein-normalised analysis (ROOTS=green exp45_vein_adjusted_days.py).

For each experiment, a results folder laid out like the pipeline's (blackbird/, pixel/) but with disk means of healthy
tissue only: batch_v1/spectra_mean_green.csv (disk minus lesion mask) instead of spectra_mean.csv (whole disk).
  blackbird/            symlink to the pipeline's results/blackbird (severity is unchanged)
  pixel/spectra_mean.csv  = spectra_mean_green.csv
  pixel/indices.csv       = the pipeline's own indices.compute() on the green spectra, kept to the same disk-days
                            (folder, name) as the whole-disk indices.csv, so both versions test the same disks
Usage: build_green_roots.py OUT   (default OUT = green_roots)
"""
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

SA = Path("/path/to/analysis")
EXP = {"Exp4": (SA / "Exp4_analysis/exp4_pipeline", "results", SA / "Exp4_analysis/batch_v1"),
       "Exp5": (SA / "Exp5_analysis/exp5_pipeline", "results_2026-12-01", SA / "Exp5_analysis/batch_v1")}
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else SA / "Exp5_analysis/green_roots"

for e, (pipe, res, batch) in EXP.items():
    sys.path.insert(0, str(pipe)); os.environ["HB_DESIGN"] = str(pipe / "design.json")  # design.py reads this
    for m in ("indices", "design", "colour"):
        sys.modules.pop(m, None)
    from indices import compute  # the pipeline's own formulas
    o = OUT / e; (o / "pixel").mkdir(parents=True, exist_ok=True)
    bb = o / "blackbird"
    if not bb.exists():
        bb.symlink_to(pipe / res / "blackbird")
    orig = pd.read_csv(pipe / res / "pixel/indices.csv", usecols=["folder", "name"])
    d = compute(str(batch / "spectra_mean_green.csv"), str(batch / "summary.csv"))
    d = d.merge(orig.drop_duplicates(), on=["folder", "name"])
    d.to_csv(o / "pixel/indices.csv", index=False)
    shutil.copyfile(batch / "spectra_mean_green.csv", o / "pixel/spectra_mean.csv")
    sys.path.pop(0)
    print(e, len(d), "disk-days ->", o)

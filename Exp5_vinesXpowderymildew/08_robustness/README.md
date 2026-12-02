# 08_robustness · Robustness checks

Disease timing per experiment (onset of >= 5 % / >= 20 % hyphae) and a lesion-free rerun: `build_green_roots.py` rebuilds the inputs from disk-minus-lesion spectra, then `ROOTS=green python 07_vein_normalised/exp45_vein_adjusted_days.py OUT`.


| Script | Purpose |
|---|---|
| `build_green_roots.py` | Lesion-free inputs for the vein-normalised analysis (ROOTS=green exp45_vein_adjusted_days.py). |
| `exp45_progress_compare.py` | Was disease faster in one experiment? BlackBird hyphae (and spores) by dpi, Exp4 vs Exp5, per genotype. |

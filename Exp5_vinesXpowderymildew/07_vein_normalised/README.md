# 07_vein_normalised · Vein-normalised association (main analysis)

Partial Spearman per genotype x experiment: feature and severity both residualised (OLS) on isolate dummies + vein density. Columns: value on each day, change from 0 dpi, change between consecutive scans. Stouffer z over the 4 resistant genotypes (per experiment and pooled), BH-FDR within column; replicated = p < 0.05, same sign, both experiments.


| Script | Purpose |
|---|---|
| `exp45_vein_adjusted.py` | Does the spectral signal of defence vs disease survive after normalising for leaf veins? |
| `exp45_vein_adjusted_byexp.py` | Vein-normalised results split by experiment (reads vein_adjusted/days_partial.csv from exp45_vein_adjusted_days.py). |
| `exp45_vein_adjusted_days.py` | After vein normalisation: which spectral signals track severity on each day, as change from 0 dpi, and between consecutive scans. |

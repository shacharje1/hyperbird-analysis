Exp5 run of the Exp4 pipeline (2026-11-27)

Copied from Exp4_analysis/exp4_pipeline with Exp5's design.json. Only the pixel (raw-cube) route: HyperBird processed only
some Exp5 disks, so the ROI route (stage 3) cannot be run. results/pixel/spectra_mean.csv and summary.csv are the Exp5
raw-cube spectra (Exp5_analysis/full_2026-11-26, same code and format as stage 4). Stage 2 run on the Exp5 workbooks.
Code change: stages 6 and 7 use reindex(ISOLATES) so a missing isolate (G19 has almost no 1 dpi scans in Exp5) shows as NaN
instead of crashing. Nothing else changed.

Exp4 (results/pixel) vs Exp5, same tests
  Stage 6  first-day NIR drop 0->1 dpi, defense vs resistant disease
           Exp4: defense drops more, p = 8.5e-08; same leaf p = 0.007; mixed model p = 9e-05
           Exp5: no difference, p = 0.13; same leaf p = 0.93; within-leaf Spearman with hyphae +0.16 (p = 0.024)
           -> does NOT repeat. Caveat: in Exp4 G19 had the largest drop, and G19 is the isolate missing at 1 dpi in Exp5.
  Stage 7  NIR drop per isolate vs disease, per vine: mostly not repeated; scan-order trend not repeated either.
  Stage 8  re-greening 3->6 dpi: defense disks gain more CIgreen than resistant disease disks
           Exp4 p = 2.2e-08, Exp5 p = 2.9e-04 (repeats); visible reflectance rises with hyphae added 3->6 dpi in both
           (rho +0.23 / +0.20). Same-leaf version: Exp4 p = 0.026, Exp5 p = 0.58 (does not repeat).
  Stage 9  sporulation: CIgreen change 3->6 dpi lower in sporulating disks, Exp4 p = 0.004, Exp5 p = 0.025; partial rho
           with spores given hyphae -0.16 / -0.17 (repeats). The 0->1 dpi measures do not repeat.
  Stage 10 index screen, Spearman of results between experiments: level 0 dpi AUC 0.96, change 0->1 0.54, 3->6 0.61, 0->6 0.42.

# 05_defense_vs_disease_screens · Defence vs disease screens (earlier analyses)

Class-based comparisons that came before the continuous severity analysis: defended (< 25 % hyphae at 10 dpi) vs diseased (>= 50 %) disks, same-leaf pairs, band gaps by day, NIR by day, index screens, unsupervised grouping, and the Exp4 vs Exp5 repeat.


| Script | Purpose |
|---|---|
| `exp45_band_gap_by_day.py` | Every band: defended minus diseased reflectance at each scan day, and whether that gap grows, shrinks or stays the same. Same method as exp45_nir_gap_by_day.py (no comparison to the first day; gap computed per day; trend… |
| `exp45_band_gap_by_day_spores.py` | Every band: no-spore minus sporulating reflectance at each scan day, and whether that gap grows, shrinks or stays the same. Same method as exp45_nir_gap_by_day.py (no comparison to the first day; gap computed per day; tr… |
| `exp45_band_gap_drop_vines.py` | Band gap (defended/no-spore minus diseased/sporulating) per day, with chosen vines left out of Exp5 (and of Exp4 for reference). Same classes, bands and same-leaf method as exp45_band_gap_by_day.py / _spores.py. Usage: e… |
| `exp45_class_spectra.py` | Average spectral change of ALL disease disks vs ALL defense disks, Exp4 and Exp5, with the Exp4 pipeline's groups. |
| `exp45_defense_compare.py` | Exp4 vs Exp5: defense vs disease with identical criteria in both experiments. |
| `exp45_force_groups.py` | Forced (unsupervised) grouping of the disks on each scan day, then: what do the groups correspond to? |
| `exp45_nir_baseline.py` | NIR (760-880 nm) level of defended vs diseased disks at every scan, and at 0 dpi inside each vine, Exp4 vs Exp5. |
| `exp45_nir_by_day.py` | NIR (760-880 nm) LEVEL at each scan day, defended vs diseased disks, Exp4 and Exp5 (levels, not day-to-day deltas). |
| `exp45_nir_gap_by_day.py` | NIR (760-880 nm): defended minus diseased at each scan day, and whether that gap grows, shrinks or stays the same. No comparison to the first day: the gap is computed separately on every day; its trend = slope of the gap… |
| `exp45_vine_spectra.py` | Diseased vs defended average change spectra, per split (hyphae / spores at 10 dpi) and inside each vine, Exp4 vs Exp5. |
| `exp5_defense_summary_figs.py` | Exp5: summary figures for the same-leaf defense vs disease comparison (two splits: hyphae and spores at 10 dpi). |
| `exp5_defense_vs_disease.py` | Exp5: spectral pattern of a successful defense vs disease development, compared ON THE SAME LEAF. |
| `exp5_drop_by_vine.py` | Exp5: per vine, the 0->1 dpi near-infrared change under each isolate against the disease that isolate caused. |
| `exp5_first_day.py` | Exp5: the first scan (0 dpi = 1.5 h after inoculation + position in the ~5 h scan) and the first day (0->1 dpi). |
| `exp5_first_pass.py` | Exp5 first pass: index trajectories and isolate effects per accession (accession x isolate x time design, no mock). |
| `exp5_index_screen.py` | Exp5: screen every index (core + Zarco-Tejada 2018 Supplementary Table 1) for defense vs disease. |
| `exp5_reaction_vs_mycelium.py` | Exp5: (1) the difference already present at the 0 dpi scan (taken shortly after inoculation), disease vs defense disks; (2) is the 3->6 dpi pattern white mycelium, or a reaction of the host? |
| `exp5_second_pass.py` | Exp5 second pass (no Blackbird needed): is the isolate effect real or scan order, when does it start, where in the spectrum. |
| `exp5_signatures.py` | Exp5 spectral signatures for every accession x isolate x time, and the isolate differences. |
| `exp5_spots.py` | Exp5: localized low-NDVI spots inside each disk, from the pixel-pass masks (batch_v1/masks/*.npz, binned NDVI maps). |
| `exp5_strong_weak.py` | Exp5: (1) the three accession behaviours, (2) strong vs weak disease disks within each vine: day-to-day spectral change. |
| `exp5_vs_exp4.py` | Exp5 as a repeat of Exp4: do the Blackbird phenotypes and the HyperBird-Blackbird link reproduce? |

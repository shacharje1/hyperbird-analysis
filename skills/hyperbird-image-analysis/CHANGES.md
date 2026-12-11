# hyperbird-image-analysis: changes of 7 Dec 2026

Draft for review. The installed skill in `~/.claude/skills/hyperbird-image-analysis/` is unchanged.
Source of the changes: the Exp4 / Exp5 grapevine powdery-mildew analysis and the skill-settings check of 7 Dec 2026
(`Exp5_analysis/skill_check_2026-12-07/`, `Exp4_analysis/skill_check_2026-12-07/`).

## Implemented in this draft

| File | Change | Tested how |
|---|---|---|
| `scripts/pixel_export.py` | New here (same file as in powdery-mildew-detection-hyperspectral): reduced per-pixel cube per disk | Used for 3,250 Exp4/Exp5 cubes |
| `scripts/settings_sensitivity.py` | New: edge-shrink / trim / fold settings compared from reduced cubes; self-check against batch spectra; group-dependent shift, correlation of changes, flag rates, relative flag, trimmed share by group | Run on Exp5 (1,470 scans): self-check 0.005 %, numbers match the 7 Dec check |
| `scripts/class_gap_by_day.py` | New: gap between two outcome classes on every day; change raw and adjusted for the first-scan level; inside the pairing unit | Run on Exp5: same-leaf gaps equal the earlier per-day analysis |
| `scripts/raw_deletion_check.py` | New: lists what is not yet extracted before raw cubes are deleted; reads only | Run on Exp5 with `--load`: 1,475 usable cubes, nothing missing except thumbnails |
| `scripts/compute_indices.py` | `PRI_HB` and `PRI570` columns added (`PRI` unchanged); `--table-indices` appends the Zarco-Tejada table | Identical to the existing Exp5 indices for all 74 shared columns |
| `scripts/design.py`, `design_template.json` | Optional `first_scan` and `outcome` fields; printed by `design.py` | `tests/cube_test.py` and `tests/run_tests.py` |
| `SKILL.md` | New sections on reduced cubes, choosing settings, raw deletion, outcome classes; new pipeline rows; PRI note | — |

## Second update, 7 Dec 2026 (after the run on Exp4 and Exp5 without raw data)

Approved by the user one by one. Everything below was tested on Exp4 and Exp5 from the reduced cubes.

| File | Change | Tested how |
|---|---|---|
| `scripts/batch_spectra.py` | `--also-shrink R2`: second mean spectrum for another edge-shrink value in the same raw pass. `folded_rel` and `bright_cut_rel` columns (relative fold flag) written when the batch is collected, with a warning when the fixed rule flags more than 30 % of scans | `tests/reduced_cube_test.py`: one pass equals two separate passes |
| `scripts/settings_sensitivity.py` | each setting's `summary.csv` now carries that setting's `frac_bright`, `frac_dark`, `trimmed_frac`, `folded`, and `folded_rel` (the batch's own flag is kept as `folded_batch`) | Exp4 and Exp5 |
| `scripts/fold_note.py` (new) | flagged-disk report at the end of every analysis: how many, which, what was done with them; writes `flagged_disks.csv` | Exp4 and Exp5 |
| `class_gap_by_day.py`, `pca_plsda.py`, `early_detection.py`, `compare_preproc.py`, `stats_by_treatment.py`, `planned_contrasts.py`, `inoc_contrast.py`, `trend_indices.py`, `outcome_stages/common.py` | call the flagged-disk report | Exp4 and Exp5 for the scripts that fit that design; `tests/run_tests.py` for the rest |
| `scripts/class_gap_by_day.py` | `--exclude FILE.csv` (sensitivity run without listed disks). `--covariates FILE.csv:cols`, **only for covariates measured before inoculation** (`first_scan: "before"` in the design, or `--covariates-measured before`); otherwise the script stops | Exp5: refused, as its first scan is after inoculation |
| `scripts/fold_review.py` | uses `folded_rel` when the summary has it | Exp4 and Exp5 review sheets |
| `scripts/compute_indices.py` | carries `folded_rel` and `fold_reason` into the indices CSV | — |
| `scripts/thumbs_from_reduced.py` (new) | thumbnails for the blind fold review from reduced cubes | Exp4 and Exp5 |
| `scripts/outcome_stages/` (new) | stages 5-10 of the Exp4 / Exp5 pipeline, packaged unchanged, with a README of their limits | same numbers as the pipeline |
| `tests/reduced_cube_test.py` (new) | emulation from the reduced cube equals `process()` on the full cube (edge shrink, trim), and `--also-shrink` | all pass |

## Third update, 7 Dec 2026: the mask fix is in the skill

The user approved it on 7 Dec 2026 ("it's ok to add rule 3 and the fix in general to the skill"). First installed as an option, off by default.

**Fourth update, same day: on by default.** After seeing Exp4 disk 202 (the one known wrong removal: a translucent area where even by eye it is hard to say whether tissue is left) the user said: "If that's the only problem I want to make the fix readily in the skill". `batch_spectra.py` now runs with rule 3 unless `--bg-fix 0` is given, stops if an output folder already holds cubes made with another setting, and `settings_sensitivity.py` settings without a third field follow the batch (`:bg0` = without, `:bg3` = with). A search of all Exp4 scans for removed areas inside the leaf found disk 202 as the only large case (5.6 % of the disk; next 1.6 %, a real hole).

| File | Change | Tested on |
|---|---|---|
| `scripts/batch_spectra.py` | `dish_like()` and `--bg-fix` (= rule 3: low NDVI, dish-like spectrum, no red edge, not brown-shaped); `--bg-fix 1` / `2` are the earlier rules, to compare only. `summary.csv` gets `dish_px`, `dish_share` | synthetic cubes; Exp4 and Exp5, all scans, from reduced cubes |
| `scripts/settings_sensitivity.py` | settings `es:tr:bg3` (also `:bg`, `:bg2`); each route's `summary.csv` carries `dish_share` | Exp4 and Exp5 |
| `scripts/fold_note.py` | `[mask fix]` block and `mask_fix_removed.csv` after every analysis | Exp5 route with the fix |
| `scripts/compute_indices.py`, `outcome_stages/indices.py` | carry `dish_share` | — |
| `tests/reduced_cube_test.py` | mask-fix checks: hole removed, dead brown tissue kept, clean disk untouched, reduced cube == full cube | all pass |

How rule 3 came about: rule 1 (by area) removed pale veins; rule 2 (per pixel, no red edge) kept veins but removed dead bleached tissue (seen on review sheets, confirmed on BlackBird images of Exp5 disks 77, 116, 119, 239); rule 3 adds the brown ratio R585-605 / R535-555, found on Exp5 disk 77 (dead tissue 1.15, agar 0.97).
Evidence: `Exp{4,5}_analysis/skill_run_2026-12-07/mask_fix_v2/` (rules 1-2, review sheets, BlackBird checks, dead vs agar) and `mask_fix_v3/` (rules 1-3, `maskfix_effects.txt`).
Known gap: translucent dead tissue (Exp4 disk 202) is still removed. Not done: the removed area is not drawn on the batch previews.

## Not verified

- The settings check was done by emulation from reduced cubes, not by running `batch_spectra.py` on raw cubes with other settings (the raw cubes were no longer on the NAS). The emulation reproduces the batch setting to 0.006 %.
- `pixel_export.py` was not re-run from this folder; it is a byte copy of the file used for Exp4/Exp5.

## Fix of 11 Dec 2026 (EXP1_NYT_MoneyMaker, 10 time points)

Approved by the user. Backup of the old files: `backup_2026-12-11/`.

| File | Change | Tested how |
|---|---|---|
| `scripts/pca_plsda.py` | Time-point markers cycle (15 shapes) instead of stopping at 6, which raised `KeyError` with more than 6 time points | Run on EXP1 (10 time points): exit 0, `pca_tests_refl.csv` identical to the local fixed run |
| `scripts/design.py` | `TIME_COLORS` (12 colours) and `SESSION_COLORS` cycle instead of dropping time points or sessions beyond 8 | Same run: 10 distinct time colours, 10 sessions |

## Edge shrink 0.05 as default (11 Dec 2026)

Decided by the user after the Exp4/Exp5 comparison of 10 Dec. Backup of the skill before the change: `/path/to/analysis/skills/backups/hyperbird-image-analysis_before_2026-12-11_edge_shrink_default/`.

| File | Change | Tested how |
|---|---|---|
| `scripts/batch_spectra.py` | `--edge-shrink` default 0.0 → 0.05; `--edge-shrink 0` gives the whole disk | Compiles; default read back from the file. Not run on a raw cube (none of Exp4/Exp5 are on the NAS) |
| `SKILL.md` | Step 3 row, the settings section and the rim note say 0.05 is the default; the 10 Dec comparison numbers added | — |

Batches made before this date (Exp4/Exp5 `batch_v1`, EXP1 runs started earlier) used 0. Resuming such a batch without `--edge-shrink 0` would mix settings: use a new output folder.

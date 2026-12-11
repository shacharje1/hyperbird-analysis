---
name: hyperbird-image-analysis
description: Process HyperBird / ENVI pushbroom hyperspectral cubes of leaf disks (white/black calibration, disk + lesion masks, per-disk mean spectra, HyperBird vegetation indices) and analyse them (treatment stats, PCA/PLS-DA, early pre-symptomatic infection detection, outcome classes such as defense vs disease). Also writes reduced per-pixel cubes so settings can be re-tested and raw cubes safely archived. Use when the user has ENVI .hdr/.raw cubes of leaf disks or plant tissue, mentions HyperBird, leaf-disk inoculation assays, dpi time points, or wants hyperspectral indices/stats/early disease detection.
---

# HyperBird leaf-disk hyperspectral pipeline

A tested end-to-end pipeline, first built for the VG3 inoculation assay on drive `HDD012` in October 2026.
It covers 520 cubes with treatments C/Bio/GS × In/nIn at 0.5 and 1.5 dpi. Every script is in `scripts/`. Run them from a project folder with a venv.
**Never write to the source drive.** All scripts only read the cubes.

```bash
python3 -m venv .venv && .venv/bin/pip install -r ~/.claude/skills/hyperbird-image-analysis/scripts/requirements.txt
cp ~/.claude/skills/hyperbird-image-analysis/scripts/*.py ~/.claude/skills/hyperbird-image-analysis/scripts/design_template.json .
```

## Step 0: get the experimental design from the user (always, before any processing)

The design changes from one experiment to the next, so **nothing about it is hard-coded**. Every script reads `design.json` from the working folder (or the path in `$HB_DESIGN`). Without that file, the scripts stop with a message.

1. **Look first.** Run `inventory.py` and list the folders, the sample-name patterns and the distinct group and condition tokens. Search the drive for any design or metadata file (xlsx/csv/txt/docx), and read the lab's own scripts for hints.
2. **Then ask the user**, showing what you found. Use AskUserQuestion where the options are clear:
   - Which folders are which **time point** (e.g. 0.5 / 1.5 / 3 dpi)? Is any time point split over **several scan sessions or days**? Which folders should not be analysed (tests, ROI experiments)?
   - Where are the **white and black references** for each folder?
   - What do the **group and condition codes** mean (treatment, inoculated or not)? Are any spellings the same thing (e.g. `nln` = `nIn`)? What do any extra suffixes mean (replicate, plate, position)?
   - **Pathogen and inoculum**, and what the **mock/control** got (e.g. a water droplet)? Which inoculated group has a matched mock with the same treatment? That pair is the clean infection contrast for early detection.
   - Which **comparisons** matter to them? These become the planned contrasts.
   - Are the same disks re-imaged at each time point? The disk ID must then be the same across folders. If labels repeat (extra disks with the same name), the **tray position** is the disk ID, not the label.
   - Was the **first scan before or after inoculation**? Write it in `first_scan`. If after, the first time point is **not a pre-inoculation baseline**: never call it one, and say that a first-scan difference can be the tissue or a fast reaction.
   - Are groups defined by a **later outcome** (e.g. BlackBird hyphae at the last day: defense < 25 %, disease ≥ 50 %) rather than by treatment? Write the measure, thresholds and pairing unit (e.g. leaf) in `outcome`, and use `class_gap_by_day.py`.
   - Are many disks **folded, curled or not lying flat**? If so, plan the fold handling below (`--trim-nir`, fold balance check, `--exclude-folded` sensitivity run, SNV comparison).
3. **Write `design.json`.** Start from `design_template.json`; `design_vg3.json` is a complete worked example. Fields:
   - `folders`: path, white, black, time, session, `analyse: false` to skip
   - `name_regex`: must define the `id`, `group` and `cond` capture groups
   - `aliases` (merge spellings) and `display` (how series names are shown)
   - `times` in order. The paired change is from the first to the last time point.
   - `groups`: series, label, treatment, inoculated
   - `contrasts`: title, a, b
   - `infection`: inoculated, mock
   - `first_scan` (before / after inoculation) and `outcome` (measure, unit, classes): optional
4. **Confirm.** Run `python design.py` to print the design, check it with the user, and save the confirmed file with the outputs. Any series in the data that isn't listed in `groups` is reported and excluded.

Analyses that need a part of the design the user doesn't have skip it or exit with a message. With one time point there's no paired change and no time model. With one session per time point there's no session check. With no mock pair, `inoc_contrast` and `early_detection` don't run.

## Step 0b: HyperBird reuse check (always, every run, before choosing a route)

The user's rule is to cut processing time by not redoing what HyperBird already did, **without losing data or quality**. A full pixel pass costs about 3–4 min per cube over USB (about 16 h for 324 cubes). Building the CSVs from HyperBird's `processed/` outputs takes about 90 s. Never assume HyperBird's outputs are good: check them on every experiment.

1. **Coverage:** every sample needs `processed/<sample>/<sample>_roi_stats.csv` and `_masks.npy`. Missing samples go through the pixel pass.
2. **Segmentation, on ALL cubes** (this is cheap because it reads only the masks): run `hb_spectra.py DRIVE inventory.csv hb_out`. It flags `hb_seg_fail` when the ROI area is below 0.8 × the folder median.
   - **Why:** HyperBird clicks the image centre (`prompt_mode center_point`). On leaf disks the centre often lands on the **midrib**, and SAM then segments only the vein. In sKarad (Nov 2026), 50 of 324 cubes (23 disks) had a vein- or speck-sized ROI of 2k–85k px instead of about 2.5M px.
   - **The failures were not random:** 31 were 258 and 19 were G19. Dropping them would bias the comparison. Montage `<sample>_mask_overlay.png` for the failed cubes and show the user.
3. **Spectra, on several cubes:** the first cube of each time point plus at least 6 random ones. Run the `batch_spectra.py --only-first` / `--only` QC pass, then `hb_compare.py DRIVE OUR_BATCH OUTDIR`. Pass criteria per cube:
   - median |HB/ours − 1| ≤ 3% and max ≤ 8% over 420–900 nm;
   - SNV r ≥ 0.999;
   - |ΔNDVI| ≤ 0.02;
   - ΔE00 ≤ 2;
   - mask IoU ≥ 0.90.

   The QC cubes alone are **not enough**. In sKarad all 6 QC cubes passed (median 0.5–1.2%, NDVI ±0.001, ΔE00 ≤ 0.25, IoU 0.98), while 15% of the experiment had failed segmentation. Step 2 is what catches that.
4. **Choose a route and tell the user what it gives up:**
   - **All spectra pass and seg failures = 0:** use the **fast route**. Run `hb_spectra.py` → `compute_indices.py` / stats / `pca_plsda.py` on `hb_out/`. Skip the pixel pass unless healthy-only spectra, per-pixel SNV or fold QC are needed.
   - **Spectra pass but there are some seg failures:** use the **hybrid route**. Run `hb_hybrid.py hb_out --list-failed` and pass that string to `batch_spectra.py --only` (add the 6 QC cubes so the ratio has shared cubes; same `--edge-shrink 0.05`). Then run `hb_hybrid.py hb_out OUR_BATCH hybrid` and analyse `hybrid/`. Never mix the two sources *without* the rescaling: HyperBird reads about 1% higher across 550–900 nm and about 3% higher at 420 nm, rising steeply below that. The script rescales our rows per band by the median HB/ours ratio. **Validated on sKarad (Nov 2026)** against the full pixel run of all 324 cubes:
     - 88% of disks in the same TS-like category (kappa 0.84), and 16/16 strong calls kept;
     - no disk flipped from one firm side to the other on any index;
     - disease-score rank r 0.98–1.00, and the same paired PSRI result.

     The disks that changed were all weak calls (1–2 indices). HyperBird alone, without the failed cubes, was clearly worse: 75% same category, and the paired test lost half its pairs. The hybrid costs about 3.5 h for 50 cubes instead of about 22 h for all of them. Its trade-offs: there are no lesion fractions or healthy-only spectra for the HyperBird cubes, and glare and fold flags exist only for the cubes we process.
   - **Spectra fail:** run the full pipeline, and show the user `hb_compare_spectra.png` before changing anything.
5. **SNV on HyperBird spectra:** use `pca_plsda.py --preproc snv` on `hb_out/spectra_mean.csv`. That is SNV of the disk *mean* spectrum, not the per-pixel SNV in `spectra_snv.csv`. Restrict to 420–900 nm (HyperBird's ratio to ours rises steeply below 420 nm) and also check `--wl-max 750`. Always report the results with and without SNV, because SNV removes real brightness differences.

## Pipeline (run in this order)

| # | Script | Does | Output |
|---|---|---|---|
| 0 | `design.py` (reads `design.json`) | Prints the experimental design every script uses. | — |
| 0b | `hb_spectra.py DRIVE inventory.csv hb_out` → `hb_hybrid.py hb_out --list-failed` → `hb_hybrid.py hb_out OUR_BATCH hybrid` | HyperBird reuse (Step 0b). Spectra come from HyperBird's ROI stats, its segmentation failures are flagged, and our pixel-pass spectra for the failed cubes are merged in, rescaled to HyperBird's level. | `hybrid/spectra_mean.csv`, `summary.csv` (`source` column), `hb_over_ours_ratio.csv` |
| 1 | `inventory.py ROOT inventory.csv` | Reads headers only. Parses `ID-Group Cond_rep` names and flags truncated or 0-byte `.raw` files and missing `.hdr` files. | `inventory.csv` |
| 2 | `preview_cube.py CUBE.hdr WHITE.hdr BLACK.hdr OUTDIR` | Checks one cube before any batch run: calibrated RGB, NDVI mask, spectra, reference plots. **Show this to the user first.** | preview PNGs, `summary.json` |
| 2b | `ref_maps.py OUT.png NAME=path.hdr ...` | Single-band maps of the reference cubes, to look for vignetting, light leaks or masks. | PNG |
| 3 | `batch_spectra.py ROOT inventory.csv OUT [--only-first] [--only "folder/name;..."] [--edge-shrink R] [--also-shrink R2] [--trim-nir F] [--bg-fix 0]` | The batch run. **Edge shrink is 0.05 by default** (since 11 Dec 2026; `--edge-shrink 0` = whole disk, to match older batches). The **mask fix is on by default** (see below): plate or agar inside the disk outline is not counted as leaf; `--bg-fix 0` switches it off; `summary.csv` gets `dish_px` and `dish_share`. `--also-shrink` writes a second mean spectrum for another edge-shrink value in the same pass (`spectra_mean_also_shrink.csv`), so old and new experiments stay comparable. Calibration, masks, spectra, **per-pixel SNV** spectra, **fold QC** and **true-colour** previews (yellow = disk, cyan = shrunk core, magenta = lesions, orange tint = too bright/trimmed, blue tint = too dark (QC only), "FOLDED" in the title) + untitled `thumbs/`. Resumable: it skips cubes that already have a JSON, so use a new OUT when changing `--edge-shrink` or `--trim-nir`. | `spectra_mean.csv` (whole disk incl. lesions), `spectra_mean_green.csv` (healthy tissue only), `spectra_snv.csv` / `spectra_snvdt.csv` (healthy tissue, per-pixel SNV / SNV+detrend), `spectra_std.csv`, `summary.csv` (incl. `circle_fill`, `frac_bright`, `frac_dark`, `trimmed_frac`, `folded`, `fold_reason`), `spectra_trimmed.csv` (with `--trim-nir`), `masks/*.npz`, `previews/*.png`, `thumbs/*.png`, `refs/`, `log.txt` |
| 3b | `pixel_export.py ROOT inventory.csv BATCH_OUT PIXELS` | **Reduced per-pixel cube of every disk** (calibrated reflectance, 2×2 binned, 10 nm bands 420–900 nm, cropped to the disk, ~1/100 of the raw size). Run it right after step 3, while the raw cubes are at hand. Resumable. | `PIXELS/<key>.npz` |
| 3c | `settings_sensitivity.py BATCH_OUT PIXELS OUTDIR [--settings "0:0,0.05:0,0.05:0.2,0:0:bg3"] [--classes CLASSES.csv]` | A third field sets the mask fix per setting: `:bg3` with, `:bg0` without; without the field a setting uses what the batch was run with. `0:0,0:0:bg3` is how to apply the fix to a batch whose raw cubes are gone. **Would another edge-shrink / trim / fold setting change the results?** Repeats the setting-dependent lines of `process()` on the reduced cubes (minutes, no raw pass), checks itself against the batch spectra, and writes one route per setting for the downstream scripts. | `report.txt`, `scans.csv`, `<setting>/spectra_mean.csv`, `summary.csv`, `indices.csv` |
| 3d | `raw_deletion_check.py inventory.csv BATCH_OUT PIXELS [--load]` | Before raw cubes are archived or deleted: lists what is not yet extracted. Reads only. | `raw_deletion_check.csv`, exit code |
| 4 | `compute_indices.py SPECTRA.csv summary.csv OUT.csv [--table-indices]` | Computes HyperBird indices (NDVI, PRI, PSRI, ARI, CIgreen, CRI1, CRI2) plus the disk colour as the eye sees it under D65 (CIELAB `L*`, `a*`, `b*`, via `colour.py`). **PRI is written under both signs**: `PRI` = `PRI_HB` (HyperBird) and `PRI570` = −PRI (Zarco-Tejada). `--table-indices` appends the 62 narrow-band indices of Zarco-Tejada et al. 2018, Supplementary Table 1. | indices CSV with `dpi`, `series`, `id` |
| 5 | `stats_by_treatment.py IND.csv summary.csv OUTDIR` | Kruskal–Wallis + ε² per dpi; pairwise Mann–Whitney (Holm, Cliff's δ); paired change between time points. | boxplots, pairwise heatmap, paired-change plots |
| 5b | `planned_contrasts.py IND.csv OUTDIR LABEL` | Planned contrasts: Bio vs C, GS vs C, Bio vs GS, GS In vs GS nIn. Holm over 21 tests each. | CSV + PNG |
| 5c | `inoc_contrast.py IND.csv OUTDIR` | Inoculated vs non-inoculated. | CSV + PNG |
| 6 | `pca_plsda.py SPECTRA.csv summary.csv OUTDIR [--preproc none\|snv\|snvdt] [--exclude-folded] [--wl-max 750]` | PCA (group, time and session tests); PLS-DA for 4 groups, time, a session check and binary contrasts. Nested CV grouped by disk, 200 permutations, VIP scores. | `pca_*`, `plsda_*` |
| 7 | `early_detection.py spectra_mean_green.csv summary.csv indices_healthy.csv OUTDIR [--wl-max 750] [--exclude-folded]` | Pre-symptomatic In vs mock signature: difference spectra with bootstrap CI and FDR, PLS-DA AUC, RGB-only baseline, cross-day and cross-time transfer on disjoint disks, band-pair index search inside CV, lesion check, and **section E: would a person see it?** That is the CIEDE2000 ΔE between group mean colours, against the natural mock disk-to-disk spread within a session, plus a colour-only (L\*a\*b\*) classifier against the full spectrum. Also the **fold balance** check (flag/trim rates by group and dpi, flag rate rising with dpi in inoculated only, trimmed-pixel spectra by group). | `early_*.png` (incl. `early_colour.png`), `colour_dE.csv`, `fold_balance.csv`, CSVs |
| 5d | `class_gap_by_day.py IND.csv CLASSES.csv OUTDIR [--a defense --b disease] [--unit leaf] [--exclude FILE.csv] [--covariates FILE.csv:cols]` | Outcome classes: the gap between two classes **on every scan day** (all disks, and inside the pairing unit), and the change from the first scan **raw and adjusted for the first-scan level**. BH q per kind of test. | `class_gap_report.txt`, `class_gap_by_day.csv`, PNG |
| 5e | `outcome_stages/` (`05_indices.py` … `10_index_screen.py`, see its README) | The class-based stages of the Exp4 / Exp5 grapevine pipeline, unchanged: first-day NIR, drop by vine, re-greening, sporulation, index screen. They assume five time points and that design; for other designs use `class_gap_by_day.py`. | `ROUTE/stats/*` |
| 7a0 | `thumbs_from_reduced.py BATCH_OUT PIXELS OUT [--flag-rel SCANS.csv] [--only-flagged]` | True-colour thumbnails from the reduced cubes, for the blind fold review when the batch wrote no `thumbs/` or the raw cubes are gone. Writes to OUT, never into BATCH_OUT. | `OUT/thumbs/`, `OUT/summary.csv` |
| any | `fold_note.py TABLE.csv [OUTDIR]` (called by every analysis script) | **Flagged-disk report**: how many disks carry a fold flag, which ones, and what was done with each in that analysis. | `flagged_disks.csv` |
| 7a | `fold_review.py BATCH_OUT` | Blind per-disk fold review: contact sheets + `fold_review.csv` for the user to confirm (yes/no). Decides what `--exclude-folded` drops. | `fold_review.csv`, `fold_review_key.csv`, `fold_review_sheet_*.png` |
| 7b | `compare_preproc.py BATCH_OUT OUTDIR [--wl-max 750] [--exclude-folded] [--input NAME=FILE]` | Same In-vs-mock PLS-DA on reflectance, SNV and SNV+detrend (of the disk mean and per pixel), side by side, incl. the cross-session and cross-time transfer tests. Decides whether normalisation helps on *this* experiment. | `preproc_comparison*.csv`, `preproc_comparison.png` |

A full run of step 3 takes about 3 min per cube on a USB HDD (2190×2000×950 uint16, 8.3 GB each), so 520 cubes take about 25 h.
- Run it in the background with `caffeinate -i` so the Mac doesn't sleep.
- Run `--only-first` first as a QC pass.
- Keep previous run folders (e.g. `batch_out_v2_*`) for comparison.

## Normalisation (SNV) and folded / curled disks

**SNV** (Standard Normal Variate): each spectrum minus its own mean, divided by its own SD (over 420–900 nm). It removes overall brightness and keeps the spectral *shape*. **SNV + detrend** also removes a 2nd-order baseline (slopes/curvature across wavelengths, e.g. a lamp tilt between sessions).
- `batch_spectra.py` does it **per pixel** (each binned 4×4 pixel normalised, then averaged; healthy tissue only) → `spectra_snv.csv`, `spectra_snvdt.csv`. `pca_plsda.py --preproc snv|snvdt` does it on the disk mean.
- Tested (`tests/cube_test.py`): for pure brightness effects (tilt, curl, shading) per-pixel SNV and SNV of the disk mean are **equally exact**; they only differ when bright and dark parts also differ in spectral shape. **Neither fixes a double layer** (fold-over raises NIR, a shape change); NIR trimming does.
- Use SNV inputs **only for classifiers** (PCA/PLS-DA/early detection). Indices, colour and difference spectra need real reflectance (SNV values are centred and can be negative).
- SNV removes brightness, and an early infection signal can partly be a brightness change (VG3: In ~4–5% darker at 420–720 nm). So it can lower AUC as well as raise it: always run `compare_preproc.py` and pick by the **transfer** rows (cross-session / cross-time), not by the within-time CV alone.

**Folded disks** (a fold-over flap, curling, cupping). Main rule: **infection must never be mistaken for a fold.** A pre-symptomatic patch is darker in NIR and/or paler in the visible, which can look like an "off-angle" pixel. So everything that *acts* (flag, trim, exclude) is built from signals infection cannot produce:
1. **Detect** (always on, in `summary.csv`):
   - `circle_fill` = leaf area / fitted circle (a folded-over flap leaves part of the circle empty; flat ≈ 1.0). Pixels that fail the NDVI mask but do not look like the dish ring outside the circle (dead brown tissue at the edge) still count as leaf, so necrosis does not lower it (`circle_fill_ndvi` = the old NDVI-only value; inner lesions are hole-filled anyway).
   - `frac_bright` = healthy pixels whose NIR plateau (780–900 nm) **or** NIR/green ratio (530–580 nm) is >20% **above** the disk median: double layers (also shadowed ones) and glare. One-sided on purpose: infection lowers NIR and/or raises the visible, moving both down.
   - `frac_dark` = >20% **below** the median: shadows, steep slopes — *or an infection patch*. **QC only**, never used to flag, trim or exclude. Expected to rise in inoculated disks as infection develops.
   - `folded` = `circle_fill` < 0.90 or `frac_bright` > 0.15, with `fold_reason`. Thresholds provisional: tune on the first real batch with the review sheets.
   - `folded_rel` (Dec 2026) = `circle_fill` < 0.90 or `frac_bright` above **this experiment's** median + 3 robust SD (`bright_cut_rel`). Written by `batch_spectra.py` when it collects the batch, and by `settings_sensitivity.py` into each setting's `summary.csv`. On grapevine the fixed rule flagged 88–93 % of scans and the relative rule 11–14 scans. When `folded_rel` exists, `fold_review.py` and `--exclude-folded` use it. **Batches made before Dec 2026** have no `folded_rel`: run `settings_sensitivity.py` once and point the analyses at the folder of the batch setting it writes (e.g. `OUT/shrink0_trim0/` with `spectra_mean.csv` and `summary.csv`); the spectra there are the batch spectra, and the summary carries the relative flag.
   - Previews: orange = too bright (or trimmed), blue = too dark (QC). `thumbs/` holds untitled true-colour crops for blind review.
2. **Clean** (`--trim-nir 0.2`): drops healthy pixels >20% **above** the median (NIR or NIR/green) from all spectra. Lesion and dark pixels are never trimmed. Cube test: folded-disk raw-mean error 2.9% → 0.5%, SNV error 0.088 → 0.001, and an early-infection patch (NIR −22%) is trimmed 0% and stays in the mean. `--trim-dark` (two-sided) exists but **would cut out that infection patch** (tested) — don't use it for infection work. The trimmed pixels' mean spectrum goes to `spectra_trimmed.csv`. Never mix settings within one analysis.
3. **Normalise**: compare SNV / SNV+detrend inputs with `compare_preproc.py` (plain shadows that trimming leaves in are a brightness effect SNV removes).
4. **Review by eye, blind** (`fold_review.py BATCH_OUT`): one row per flagged **disk** (not per scan), blind codes, contact sheets of each flagged disk across all time points with no group shown, `fold_review.csv` with an empty `confirmed_folded` column (yes/no) for the user, `fold_review_key.csv` = un-blinding key. Disks flagged at the **first scan** are suggested "exclude" (no infection effect yet, so it can only be geometry); disks flagged **only at later scans** are "review" and never excluded automatically. Rule for the user: if you can't see a fold, the disk stays in. Re-running keeps answers. With spray inoculation (whole disk) there is no inoculation site to check against.
5. **Check for confounding** (`early_detection.py` → `fold_balance.csv`, always on ALL disks): flag rate, `circle_fill`, `frac_bright`, `trimmed_frac` per group and dpi (`frac_dark` reported, not judged); WARNING if unbalanced, a separate WARNING if the flag rate **rises with dpi in inoculated disks more than in mock** (= the flag reacting to infection), and with `spectra_trimmed.csv`, `trimmed_pixels_balance.csv` + WARNING if the trimmed pixels' NIR/green differs between groups. Mock disks are the reference: whatever is flagged there is pure geometry. Synthetic fold-bias test (67% mock vs 10% inoculated folded, folded 7% darker): raw reflectance inflated at the first time point (AUC 0.79 vs 0.71; 0.77 vs 0.70 for SNV in another run), colour-only AUC 0.83 from fold brightness alone; SNV not inflated.
6. **Sensitivity run**: the main analysis always keeps every disk. Rerun steps 6–7b with `--exclude-folded` (drops whole disks, all time points: confirmed "yes" in `fold_review.csv`, plus unreviewed first-scan flags; later-only flags kept) and report both. If they disagree, find out why — don't pick the nicer one.
7. **Always tell the user about flagged disks.** Every analysis script ends with a `[flagged disks]` block and writes `flagged_disks.csv`: how many scans and disks are flagged, by which rule, the list of disks (id, group, days flagged, bright share, circle fill), and what was done with each: kept, left out (and by which option), or not part of that analysis for another reason. **Relay that block to the user after each analysis, in your own words: the number, the disks, and what happened to them.** Never leave a disk out without it appearing there.
8. **Covariate** if needed: `folded`, `circle_fill`, `frac_offangle`, `frac_bright`, `frac_dark` and `trimmed_frac` are carried into the indices CSV.

Practical tips for scanning: weigh disks down with a thin glass/quartz slide or lay them on damp filter paper, abaxial side down; punch from flat leaf areas between major veins; scan soon after punching (disks curl as they dry).

## Reduced cubes, settings and raw data (added Dec 2026, from Exp4/Exp5)

**What the reduced cube is.** `pixel_export.py` keeps each disk pixel by pixel but smaller: 2×2 pixels averaged, 10 nm bands from 420 to 900 nm, cropped to the disk, about 70 MB instead of 9 GB. It is an **extra** output. The batch pass still reads the raw cubes, and the mean spectra and indices still come from the raw data at full spectral resolution.

**Why it is a standard step.**
- Edge shrink, trimming and the fold flag depend only on which pixels are averaged. `settings_sensitivity.py` recomputes them from the reduced cubes in minutes, instead of one 3-minute raw pass per cube per setting.
- It is the input for pixel-level work (the powdery-mildew skills: registration to BlackBird, rings around colonies).
- It checks itself: the batch setting rebuilt from the reduced cubes must match the batch spectra. On Exp4 and Exp5 (2,780 scans) the largest difference in any 10 nm band was 0.006 %.

**Choose settings with evidence, per experiment.** Run step 3c before fixing `--edge-shrink` or `--trim-nir`, and read three things in `report.txt`:
1. **Does the shift differ between groups or classes?** A uniform shift changes absolute values only. A group-dependent shift changes results.
2. **Do the per-disk changes over time still correlate with the batch setting?** Below about 0.9 the paired tests will move.
3. **How many scans does the fold rule flag?** Above 30 % the fixed thresholds do not suit the tissue, and the report says so.

**What Exp4 and Exp5 (grapevine, powdery mildew) showed.**
- `--edge-shrink 0.05`: NIR +0.008, NDVI +0.008, per-disk r > 0.97, no test changed direction. Safe; absolute values differ, so never mix shrink settings.
  - **Full check, 10 Dec 2026** (0 against 0.05, both with the mask fix, all downstream analyses rerun; `cross_experiment_2026-12-07/shrink05_2026-12-10/shrink0_vs_shrink05.txt`): defense-against-disease effects correlate 0.99+ between the two versions, no test is significant in both with opposite sign, PLS-DA AUC moves by 0.014 at most. **The exception is the PSRI change over time** (Exp4 change 0→6 dpi d −0.38 → −0.09; Exp5 −0.50 → −0.21): it depends on whether the rim is in the mean. Levels shift (NIR +0.17 SD, PSRI −0.2 SD, a\* −0.35 SD), slightly more in defense disks.
  - **0.05 is the main version for Exp4 and Exp5 from 11 Dec 2026** (user decision) and the default of `batch_spectra.py`. For a batch made with 0 whose raw cubes are gone, make the 0.05 spectra with `settings_sensitivity.py --settings "0:0,0.05:0:bg3"`; that script copies the batch `summary.csv`, so correct its `edge_shrink` column afterwards.
- `--trim-nir 0.2`: removed a **quarter of healthy tissue** (median 22–25 %), more from disease disks (26–29 %) than defense disks (21–25 %) at the first scan. In Exp4 it removed the first-day NIR difference between the classes entirely (d +0.67 → 0.00) and flipped the sign of 8 of 117 larger index effects. **Do not trim on such tissue without this check.** A result that exists only in the brightest pixels needs a look at where those pixels are before it is reported either way.
- The fold rule flagged 73–90 % of scans (median bright share 0.22–0.25 against the 0.15 threshold). The flag rate fell with dpi, so it was not reacting to infection, but it could not separate folded disks. `settings_sensitivity.py` also prints a **relative flag** (bright share above the experiment's median + 3 robust SD, or `circle_fill` < 0.90); confirm any flag with `fold_review.py` before excluding disks.
- The too-dark share rose with dpi, as expected for infected tissue. It stays QC only.

**Before raw cubes are archived or deleted** run `raw_deletion_check.py ... --load`. It must report nothing missing. Even then, deleting the raw cubes gives up:
- spectral detail finer than 10 nm at pixel level (the disk mean spectra keep full resolution), and everything below 420 or above 900 nm per pixel;
- spatial detail finer than 2×2 pixels, and everything outside the disk crop;
- any reprocessing from raw: new calibration, new masks, a different white or black reference;
- previews and thumbnails that were not written (the blind fold review needs `thumbs/`).
Keep a backup copy of the raw cubes somewhere if any of that may be needed. Recover truncated cubes from the acquisition computer **before** deleting anything.

**Mask fix (`--bg-fix`, in the skill and ON BY DEFAULT since 7 Dec 2026).** On shrunken, curled or folded disks the fitted outline also covers plate or agar. `--bg-fix` removes it from the disk mask before anything is averaged, so it changes every spectrum of the disks it touches.
- **Rule (rule 3):** a binned pixel inside the outline is plate when its smoothed NDVI is below 0.55, its spectrum is close to the dish ring just outside the circle, its red edge (R770–800 / R670–690) is at most 1.3 × the ring's, **and** its brown ratio (R585–605 / R535–555) is at most 1.08 × the ring's. Connected areas of at least 75 such pixels are removed, with a 2-pixel margin.
- **Why each test:** pale veins are as bright as the plate but keep a red edge. Dead, bleached tissue has no red edge but is brown: its reflectance keeps rising from green to orange, while plate and agar have a weak green peak and fall (checked against BlackBird images on Exp5 disks 77, 116, 119, 239).
- **Known gap:** translucent (cleared, not brown) dead tissue is still removed (Exp4 disk 202, 6 dpi). The rule removes more from defended than from diseased disks (they shrink more), so it can move class comparisons.
- **Use:** new batches get the fix without any option. `--bg-fix 0` runs without it (only to match a batch made before 7 Dec 2026). A batch folder cannot mix the two: the run stops if the folder holds cubes made with the other setting. Batches made before 7 Dec 2026 (Exp4, Exp5 `batch_v1`) have no fix; without raw cubes, apply it with `settings_sensitivity.py --settings "0:0,0:0:bg3"` and analyse `settings/shrink0_trim0_bgfix3/`. Never mix fixed and unfixed spectra in one analysis, and say which one a result comes from. For an experiment that was already reported without the fix, show the main results with and without it side by side.
- **Always report it:** every analysis ends with a `[mask fix]` block (from `fold_note.py`) and writes `mask_fix_removed.csv`: in how many scans area was removed, and which scans lost more than 10 % of the disk. Relay it with the flagged-disk block. Look at the largest removals by eye before trusting them.
- **Tested on Exp4 and Exp5 (all scans, from reduced cubes):** median 0.6–0.7 % of the disk removed, more than 20 % in 11–13 scans; 0 sign changes among the larger index effects; Exp4 first-day NIR unchanged (d +0.67), Exp5 first-day NIR weaker (d +0.31 → +0.20, p 0.024 → 0.09). `--bg-fix 1` and `--bg-fix 2` are the two earlier rules, kept only to compare (1 also removes pale veins, 2 also removes dead tissue).

**Late or repaired cubes.** Re-run `inventory.py`, then `batch_spectra.py --only` and `pixel_export.py --only` for the new cubes (both are resumable). Write each re-analysis to a **new dated folder**; never overwrite an earlier run, so the effect of the new cubes can be shown.

## Outcome classes and paired units (added Dec 2026)

When groups are defined by a later outcome instead of a treatment (defense vs disease from BlackBird at the last day):
- **Compare the classes on every day**, not only as change from the first day (`class_gap_by_day.py`). In Exp4 and Exp5 the classes already differed at the first scan (lower NIR and CIgreen in disks that later became diseased).
- **Report every change raw and adjusted for the first-scan level.** Most of the "larger NIR drop in defense disks" was their higher starting value coming down.
- **Pair inside the unit that shares tissue** (the leaf, when one leaf gives one disk per isolate). Pooling all disks confounds class with accession.
- **A difference on the day the class is defined is the outcome itself**, not an early signal.
- **Nothing replaces replication.** With about 20 paired leaves no single test survived correction in either experiment; the evidence was the same direction in two experiments.
- Vein visibility and pale area at the first scan explained much of the steady signal. Record leaf position and, if possible, scan once before inoculation and include mock disks on every leaf.
- **Covariates only from before inoculation.** `class_gap_by_day.py --covariates` regresses per-disk traits out of the class effect. It runs only when `design.json` has `first_scan: "before"` (traits taken from that scan) or with `--covariates-measured before` (traits recorded independently of the scans). Otherwise it stops. Reason: without a scan before inoculation nobody can say which part of a first-scan trait is the leaf and which part is already a reaction to the inoculum, so adjusting for it could remove part of the effect under test. In Exp4 and Exp5 the first scan was after inoculation, so the covariate result there is exploratory only and is not part of the standard run.
- **Leaving out flagged disks** (`--exclude FILE.csv`) is a sensitivity run next to the main one, never instead of it. The report lists the disks left out.

## Colour (`scripts/colour.py`)

- Reflectance → CIE XYZ → CIELAB / sRGB, with the **same maths as HyperBird's `hsi2color_zarr.py`**:
  - CIE 1931 2° colour-matching functions and a D illuminant (D65 by default; D50, D55 and D75 are also available) from `reference/D_illuminants.mat`, which is the HyperBird engineer's file of standard CIE tables;
  - PCHIP interpolation to the camera bands, trapezoid integration up to 780 nm, and a perfect white normalised to L\* = 100.
- Verified: the output is identical to a port of their code to 1e-6 (this is in the tests).
- `delta_e00` = CIEDE2000. As a guide: below 1 is not perceptible, 1–2 only side by side on close inspection, above 2 noticeable.
- The `.mat` is found next to `colour.py`, then in `../reference/`, then in this skill's `reference/`, or at `$HB_ILLUMINANTS`.
- Use ΔE to back up "before visible symptoms" claims. In VG3, GS In vs mock was ΔE00 0.74 at 0.5 dpi, below perceptible and smaller than the typical disk-to-disk spread, and colour alone gave AUC 0.52 against 0.88 for the full spectrum. At 1.5 dpi it was ΔE00 1.04, perceptible only side by side, with colour alone at AUC 0.77.

## HyperBird's own processing (for comparison; the engineer's source is kept in `reference/hyperbird_source/`)

- **Their pipeline:**
  - It watches the dataset folder while scanning: ENVI → Zarr → white and black one-row references → flat field → true colour → segmentation → ROI mean/std spectra.
  - Outputs go to `<dataset>/processed/<sample>/`: `<sample>_roi_stats.csv`, masks `.npy`, colour PNGs and `metadata.json`, plus `<dataset>_roi_spectra.csv` for all samples combined.
- **Same as ours:** white averaged per column only inside the round puck (their flat field does receive the puck-masked one-row reference), reflectance = (raw − dark)/(white − dark), and ROI mean/std spectra.
- **Differences, and why we keep ours:**
  - **Black reference:** their mean over all rows has no light-leak filter. We drop the leak lines.
  - **Missing white:** if the puck isn't found they use a whole-frame white, which was our original 15% bug. Columns outside the puck are filled from the mean of the 200 edge columns. We leave those columns NaN and flag `near_white_edge`.
  - **Puck finder:** it keeps the larger of the bright and dark regions after Otsu, which could be the background when the puck is small.
  - **Clipping:** reflectance is clipped to 0–1, which biases means where there's glare. We don't clip.
  - **Segmentation:**
    - SAM3 clicks the image centre (disks aren't always centred), or GSAM2 uses the text "circle shaped leaf".
    - Without a model they fall back to Otsu on grey, and a mask of ≥98% of the frame is rejected.
    - Neither separates lesions. Our NDVI + RANSAC circle + lesion mask is built for leaf disks. SAM/GSAM2 is the better option for irregular objects (fruit, whole leaves) and needs a GPU and model weights.
  - **Edge shrink:** they erode the ROI by 5% of its inscribed radius. We offer the same as `--edge-shrink`.
- **Sample order:** when polling, files are sorted by numeric prefix and `white`/`black` sort last. Samples seen before the references fail with "Missing refs" and are retried.

## Tests: run after changing any script

`tests/run_tests.py WORKDIR [--real BATCH_OUT --real-design design.json] [--seed N] [--repeats 2] [--jobs 6]`

It runs steps 4–7 on several designs, each repeated, and checks two things: that the CSVs are byte-identical across repeats, and that every step either succeeds or skips cleanly. The designs:
- **`syn3`:** synthetic data from `tests/make_synthetic.py`, with 3 time points, 2 sessions at the first one, and a different name pattern.
- **`syn1`:** a single time point.
- **`syn2_bare`:** no contrasts and no mock pair.
- **`syn3_foldbias`:** as `syn3`, but folded disks far more common among mock disks: the fold balance check must flag it.
- **`syn3_lateflags`:** as `syn3`, but 40% of inoculated disks flagged only at the last scan (a flag reacting to infection): the rising-flag warning must fire, `--exclude-folded` must keep those disks, and `fold_review.csv` must be blind and list them as "review".
- **With `--real`:** the real design, a 3-group/one-session variant, and a first-time-point-only variant.

It also checks `colour.py` (white → L\* = 100; identical to HyperBird's colour maths). On `syn3` it checks that the planted truth is recovered:
- the null contrast gives no hits;
- the infection direction is right (CIgreen, NDVI and CRI1 up, ARI down);
- AUC rises as the planted effect grows;
- the size of the planted −8% is recovered;
- the session check finds the planted lamp tilt;
- the half-infected group falls in between;
- every normalised input (SNV, SNV+detrend, disk mean and per pixel) keeps the planted (shape) signal, AUC > 0.8;
- the fold balance check passes when folding is balanced and fails in `syn3_foldbias`; `--exclude-folded` drops the folded disks.

`tests/cube_test.py` (no arguments, ~5 s) runs `batch_spectra.process()` on small synthetic cubes: flat, curled, folded, an **early-infection patch** (NIR −22%, VIS +10%) and an **edge necrosis** (NDVI < 0.15). It checks the fold flags, that per-pixel SNV recovers the true shape under brightness distortion, that SNV does not fix a double layer and one-sided trimming does, that the infection patch is never flagged or trimmed and stays in the mean (while `--trim-dark` would cut it), and that necrosis does not lower `circle_fill`.

Validated in Oct 2026: 5 seeds plus the real VG3 data, all identical across repeats, all checks passing. Nov 2026 (SNV + fold handling): seeds 0, 10, 20 + `cube_test.py`, all passing. Keep fold labels on a separate random stream in `make_synthetic.py` (otherwise the standard scenarios' spectra change and the size checks become seed-dependent). Check effect *direction and size*, not the number of p < 0.05, because that count swings with n = 30 per group.

## Design-driven parts (all in `design.json`, read by `design.py`)

- **Reference map:** `folders[].white/black`, used by `batch_spectra.py`, relative to the drive root. Check where the references actually are. In VG3, folder `1`'s white had been moved into `1/process_roi/`.
- **Time point and session:** taken per folder, not parsed from folder names.
- **Groups, colours, labels, contrasts, and the inoculated/mock pair.**
- **Sample names:** `name_regex` (used by `design.annotate`), plus `inventory.NAME_RE` for the inventory. VG3 names mixed spaces and underscores (`158-Bio In_0`, `273-GS_nln_`, `008-GS_nIn` with no rep), so the regex accepts `[ _]` and makes the rep optional.
- **Spelling aliases:** in VG3, `nln` was a typo for `nIn`; `aliases` merges them and `display` shows `nIn`.
- **Header-less cubes** (not part of the design): some `.raw` files have no `.hdr`. Acquisition settings are identical, so the folder's white header is borrowed (`header_borrowed` column).

## Bug fixes and lessons, all already built into the scripts

**Calibration** (R = (raw − K) / (W − K))
- The white panel is a **round target** that doesn't cover the whole scan. Averaging white over all lines made W about 15% too low, so reflectance came out too high. W is now averaged per (sample, band) only inside the target mask: `white_target_mask`, threshold 0.5 × p99 at 650 nm, then fill-holes, then erosion. A threshold of 0.8 gave a striped half-circle.
- **The black reference has light-leak lines** at the end of the scan. Lines brighter than 1.5 × the median are dropped, ±5 lines (`black_good_lines`).
- Columns the white target doesn't cover stay NaN. `near_white_edge` flags disks near those columns.
- Only 400–900 nm is kept; the camera covers 395–999 nm, but the ends are noisy. The 12-bit saturation count is logged.
- References are cached per folder in `refs/*.npz`.

**Masks** (on 4×4 binned NDVI; `leaf_masks`)
- v1 (largest component with NDVI > 0.4) **fragmented on veiny leaves**. One disk kept only 87k px, which shifted R800 by 0.1. Fix: binary closing across pale veins.
- `binary_closing` with the default border **trimmed disks touching the frame edge**. Fix: pad before closing.
- **White streaks or threads split disks.** Fix: join green pieces within `JOIN_B` of the main piece.
- **Lesions at the disk edge were dropped**, because they're not green. Fix: fit a RANSAC circle to the green outline (leaf disks are punched circles). The disk mask is the circle minus dish background (NDVI ≤ 0.15).
- **An absolute lesion threshold (NDVI < 0.3) caught nothing**, because necrotic tissue sits at about 0.33–0.42. The threshold is now relative: NDVI < median green NDVI − 0.12. After that, an opening removes veins, and pieces whose minor axis is below 0.09 × radius are dropped (streaks, cut-edge rims).
- Empty wells and failed scans: there's no circle fit when green < `MIN_GREEN_B`. `low_tissue` is set in `collect()` (green px < 0.5 × the folder median), and those cubes are excluded downstream.
- **Always QC visually:** montage the previews with the highest lesion fractions and the outliers. Tears and edge damage that are already present at the first time point are physical damage, not disease.

**Indices**
- **PRI sign.** HyperBird's PRI is (R531 − R570)/(R531 + R570). Zarco-Tejada's PRI570 is the reverse. Earlier project copies of `compute_indices.py` silently used one or the other. Both are now written (`PRI` = `PRI_HB`, `PRI570`); name the one you report.
- These match HyperBird's own output exactly. PRI and PSRI use the ±5 nm mean; NDVI, ARI, CIgreen, CRI1 and CRI2 use the nearest single band. Using ±5 nm everywhere does **not** match. See `reference/HyperBird_Index_Guide.pdf`.

**Code and environment**
- **exFAT output drives:** macOS writes `._*` AppleDouble files next to every output. Every glob must skip names starting with `._` (the sKarad QC run crashed in `collect()` on them). Run `dot_clean -m DIR` after writing.
- pandas 3: no `applymap` (use `.map`). String columns are Arrow-backed, so use `.to_numpy(object)` before comparing to NumPy arrays.
- skimage: use `CircleModel.center/.radius` and `axis_minor_length`.
- A label left as NaN (a name without a rep suffix) breaks StratifiedGroupKFold. Check `series.isna()` after loading.

## Analysis lessons (from VG3; check whether they recur)

- **The cut-edge rim** (outer ~10% of disk area) is about 2% darker in green and NIR. Shrinking the disk by 5% of its radius (`--edge-shrink 0.05`) raised NDVI by +0.007 (about half the disk-to-disk SD), L\* by +0.3 and NIR by +2%. That was nearly the same in GS In and GS nIn (16 cubes tested), and per-disk values correlated r > 0.99 with and without the shrink, so group comparisons barely change but absolute values do. **`--edge-shrink 0.05` is the default since 11 Dec 2026** (confirmed on Exp4/Exp5 with `settings_sensitivity.py`): it gives cleaner tissue spectra and matches HyperBird's ROIs. VG3 itself was processed without it (shrink 0 reproduces those spectra exactly). Never mix shrink settings within one analysis.

- **The NIR ripple at about 780/800/840 nm** is an instrument or session artefact. It shows up in PC3 and in the VIP peaks. Run multivariate models with `--wl-max 750` as the main analysis or as a robustness check.
- **Scan session dominates the spectra.** Two 0.5 dpi sessions on different days separate 99.6% in PLS-DA, which is as much as 0.5 vs 1.5 dpi does. **The time effect is therefore confounded with scan day.** Always run the session check, and always say this when reporting time differences. Also check that groups are balanced across sessions, and that scan order is randomised across groups (Kruskal–Wallis of ID by group).
- **CV must group by disk ID**, because the same disk is re-imaged at each dpi. Cross-time transfer must test on *other* disks (`transfer_disjoint`), or the model just recognises the same leaf.
- **Choose the number of LVs with nested CV** and run a permutation test. If models pick the maximum LV count, the differences are subtle and multi-band; be cautious and test transfer.
- **Within-day accuracy can hugely overstate generality.** In VG3 at 0.5 dpi, In vs mock reached AUC 0.91–0.98 within a day but only 0.63 across days. Report the cross-day number.
- **The RGB-band baseline** (B 450–490, G 520–570, R 620–680 nm) shows whether a difference is a colour change or truly hyperspectral.
- **Healthy-only spectra** (`spectra_mean_green.csv`) are the right input for pre-symptomatic claims.
- VG3 results for reference:
  - At 1.5 dpi, inoculated disks were about 4–5% darker across 420–720 nm (FDR-significant, no lesions), with NIR unchanged.
  - A model trained at 1.5 dpi detected 0.5 dpi inoculation on other disks with AUC 0.78.
  - Important bands: red edge 690–720 nm, green about 510 nm, blue about 400 nm.

## Paired leaf designs (learned on sKarad, Nov 2026)

- **The design:** each genotype gives one leaf, and two disks from that leaf get one isolate each. The leaf is the unit, so:
  - use `paired_isolate.py IND.csv OUT` for indices: (A − B) per leaf and its **change since the first time point**, Wilcoxon across leaves, Holm;
  - use `paired_spectra.py SPECTRA.csv SUMMARY.csv OUT [--snv]` for the same difference-in-differences per band, with a bootstrap CI and BH-FDR;
  - run `pca_plsda.py --cv-group '_(T1[67]_\d+|ThompsonSeedless)_'` so both disks of a leaf stay in the same fold;
  - groups with fewer than 5 disks are left out of the PLS-DA models (MIN_CLASS) and noted in the summary.
- **Check scan order against treatment first.** In sKarad the isolates were scanned as separate blocks (G19 at positions 3–29, 258 at 81–107). The 258 disks were already 4–5% brighter in NIR at **0 dpi**, and PLS-DA "separated" the isolates at 85% accuracy before infection. Treat level comparisons between blocks as uninterpretable and use only the change since 0 dpi. If PLS-DA separates groups well at the first time point, suspect a confound before anything else.
- **Susceptibility screens:** when the experiment's purpose is to find out which genotypes are susceptible, the marker or genotype class is the *hypothesis*. Never use it as a healthy reference, to normalise, or to pool. Report per genotype × isolate, define the disease direction only from the known susceptible check (`disease_signature.py`: each disk compared with itself, projected on the check's change), order rows by the result, and show the marker score only as a label. Each day's white and black scans already remove day lighting; HyperBird's RGB PNG backgrounds are not a usable brightness reference (they scatter about 9% per cube and may be normalised per image).
- **Glare and curling look like disease** in mean spectra: shiny patches on a curling disk raise visible reflectance just as a white mildew film does (sKarad T16_5 × G19). Always check the top-scoring disks by eye, and prefer the pixel pass, which flags off-angle and glare pixels.
- **The NIR ripple returns in SNV difference spectra.** An identical wiggle at 780–850 nm at every time point, and in every genotype class, is the instrument artefact interacting with the scan block. Use `--wl-max 750` or ignore it, and never report it as biology.

## Working design used in VG3 (example only: `scripts/design_vg3.json`; never assume it for a new experiment)

- **Treatments:** C = untreated, Bio = biological fungicide, GS = grower-standard fungicide. In = inoculated, nIn/nln = mock. Mock disks got a water droplet.
- Only GS has a mock group, so **GS In vs GS nIn** is the clean infection contrast.
- **Folders:**
  - `20250710_VG3_0.5dpi/1`: IDs 3–157.
  - `20250710_0.5dpi_pt2`: IDs 158–291.
  - `recupero_VG3_1.5dpi_precisi`: the same disks at 1.5 dpi.
  - `process_roi/`: the lab's own time-series and ROI script. It is excluded from the stats.
- There's no design or metadata file on the drive. Ask about pathogen, inoculum, which scans exist (e.g. 3 dpi) and what the rep suffix means.

## Reporting

- Send figures with SendUserFile as they're produced. The user often follows remotely, so write closing messages as full text.
- Give effect sizes and plain-language direction, not just p-values. Always state the caveats: session confound, cross-day transfer, and the possibility of inoculum residue on the leaf surface.

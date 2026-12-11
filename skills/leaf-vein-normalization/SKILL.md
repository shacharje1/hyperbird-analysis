---
name: leaf-vein-normalization
description: Find leaf veins on HyperBird leaf-disk scans, measure vein traits per disk (vein density, vein share, major veins, vein contrast), and normalise spectral results for them, so that a difference between groups (defense vs disease, treatments) can be told apart from a difference in how veiny the disks are. Also holds the pixel-level vein mask and its filter levels (all veins vs main veins only) for work close to colonies. Use when the user asks about vein normalisation, vein calibration, vein adjustment, vein traits or vein density, whether a spectral signal is "just the veins", how veins are identified or which vein filter level to use, or wants veins masked out of pixel-level analyses. Needs hyperbird-image-analysis (batch masks with the NDVI map).
---

# Leaf-vein normalisation (HyperBird leaf disks)

Built on Exp4 and Exp5 (grapevine × powdery mildew, 1 Dec 2026) and reused on the two sKarad trays (10 Dec 2026).
Veiny disks got more disease, and much of the steady spectral difference between defense and disease disks went with the veins. This skill measures the veins and takes them out.

Two separate tools, for two scales. Do not mix them up:

| | Disk level (normalisation) | Pixel level (mask) |
|---|---|---|
| Script | `vein_traits.py`, `vein_adjust.py` | `vein_pixel_mask.py` |
| Image | NDVI map of the batch run, binned 4 × 4, about 42 µm per pixel | full-resolution NDVI, about 10.6 µm per pixel |
| Detector | Sato ridge filter (dark ridges) | black top-hat (local NDVI dip) |
| Result | one number per disk, used as a covariate | pixels left out of ring and colony measurements |

Python: the `hb` environment of hyperbird-image-analysis plus `scikit-image` and `statsmodels`.

## Rules

- **Veins are a leaf trait.** They may be used as a covariate even when the first scan is after inoculation (user decision, 10 Dec 2026). This holds for vein anatomy only, not for first-scan index levels or pale area.
- **Measure on the first scan of each disk.** Later scans carry disease.
- **One call, one set of filter levels.** The levels are percentiles pooled over the disks of the call. Values from two calls are comparable only if the second call reuses the first one's levels (`--thresholds`).
- **Look at `vein_check_sheet.png` before using the traits** (see "Known limits").
- **Report every result without and with the vein adjustment, side by side.** The unadjusted result is not wrong; the pair shows how much goes with the veins.
- A disk is its tray position, not its label.

## 1. Find the veins and measure them: `vein_traits.py`

```bash
python vein_traits.py OUT --masks Exp4=Exp4/batch_v1/masks:'*_0dpi__raw__*.npz' Exp5=Exp5/batch_v1/masks:'*_0dpi__raw__*.npz'
```

**How a vein is identified.** Veins have lower NDVI than the lamina, so they are dark ridges in the NDVI map.
1. Area used: the disk core of the batch run, without too-bright pixels (curled or folded parts; `--keep-offangle` keeps them), eroded 8 px. Disks with less than 20,000 px left are skipped and listed in `skipped.csv`.
2. **All veins:** Sato ridge filter for dark ridges at sigma 1 and 2 px. A pixel is vein when the response is above the **fine level**.
3. **Major veins:** the same filter at sigma 4 and 6 px, response above the **major level**, and only pieces at least 60 px long.

**Filter levels.**
- Fine level = 80th percentile, major level = 95th percentile of the filter response, pooled over 3,000 random pixels from every third disk of the call (`--fine-pct`, `--major-pct`).
- The levels used so far (written to `thresholds.json` on every run):

| Run | Fine level | Major level |
|---|---|---|
| Exp4 + Exp5, 0 dpi, 605 disks | 0.03170 | 0.07015 |
| sKarad Oct + Nov, first scan, 338 disks | 0.03209 | 0.07568 |

- To add disks to an existing analysis, pass the old levels: `--thresholds 0.03169551,0.07014731`.

**Traits** (`vein_traits.csv`):
- `vein_len`: vein skeleton length per 1,000 px of area. **This is the covariate used for normalisation.**
- `vein_frac`: share of the area on veins.
- `areole_n`, `areole_area`: enclosed lamina patches per 10,000 px and their median size.
- `major_frac`, `major_len`, `major_width`: major veins.
- `vein_contrast`: lamina NDVI minus NDVI on the vein skeleton.
- `ndvi_tex`: local NDVI texture in the lamina.

The core comes from the batch masks, so the traits depend on the batch's edge shrink. Use masks of one setting.

## 2. Normalise for the veins: `vein_adjust.py`

Make one table with a row per disk: outcome, features, vein traits, strata, cluster unit. Then:

```bash
python vein_adjust.py table.csv OUT --outcome cls --features NDVI,CIgreen,NIR --veins vein_len --strata accession,isolate --cluster leaf
```

For each feature it gives, without and with the veins in the model:
- `d_plain`, `d_veins`: the class gap (or slope) in SD of the feature, from `z(feature) ~ outcome + strata [+ veins]`, standard errors clustered.
- `rho_plain`, `rho_partial`: Spearman after removing strata, and after removing strata and veins from both feature and outcome.
- `r2_veins`: share of the feature's variance the veins add.
- A printed summary: tests significant without and with veins, and the slope of `d_veins` on `d_plain` (1 = veins change nothing).

Three ways to normalise were used; say which one a number comes from:
- **Severity only:** the outcome is residualised on isolate + `vein_len` ("more or less diseased than its veins predict").
- **Partial:** feature and outcome are both residualised. This is `rho_partial`, and the stricter test.
- **Covariate:** the vein traits enter the class model (`d_veins`). sKarad used `vein_frac`, `vein_len`, `major_frac`, `vein_contrast` together.

## 3. Pixel-level vein mask: `vein_pixel_mask.py`

For rings around colonies and other pixel work. A vein is a local dip in NDVI, measured with a black top-hat at two scales (fine: gaussian 1, size 9; coarse: gaussian 3, size 41).

| Level | Rule | Use |
|---|---|---|
| `all` | fine dip > 0.04 or coarse dip > 0.05, dilated 1 px | the default of powdery-mildew-detection-hyperspectral (`valid_mask`) |
| `main` | coarse dip > 0.15, no dilation | **work close to hyphae** (chosen 10 Dec 2026) |
| `none` | no vein mask | sensitivity run |

- On Exp4 and Exp5, `all` flagged 64–83 % of the disk core and removed 87–94 % of the ring pixels next to colonies. Ring pixels used were 10–11 % (Exp4) and 5–6 % (Exp5).
- With `main`, colonies with ring values rose from 1,448 to 2,571 (Exp4) and from 1,442 to 2,114 (Exp5). The browning-vs-growth result stayed null either way.
- Check a new experiment by picture (vein mask over the BlackBird image) before choosing a level.

## What was found

- **Veiny disks get more disease.** Disease minus defense in `vein_len`: Exp4 d +0.78, Exp5 d +0.90 (both p < 0.001, within accession and isolate). Inside the same leaf: Exp4 +0.71 (p 0.001), Exp5 +0.02 (p 0.94). sKarad Nov: Spearman with hyphae at 10 dpi +0.20 (p 0.012).
- **Veins go with the steady spectral signal.** Lower NIR, flatter red edge and lower CIgreen on more-diseased disks all correlate with vein density (ρ −0.4 to −0.86 at 0 dpi).
- **Adjusting removes about 30 % (partial) to 60 % (severity only) of the day-by-day signal**, counted as features at p < 0.05: Exp4 3,746 → 2,720 / 1,701; Exp5 2,280 → 1,665 / 1,006.
- **Exp5, first-scan levels, class gap without → with `vein_len`** (192 disks; run of 11 Dec 2026): NIR −1.03 → −0.49, CIgreen −0.92 → −0.39, red-edge ratio −0.90 → −0.43, NDVI −0.65 → −0.39; all still p < 0.05. ARI +0.46 → +0.34 (p 0.07).
- **sKarad:** vein covariates changed little for changes over time (slope 0.85–1.15) and more for levels (slope 0.66–0.92).

## Known limits

- **`vein_len` is vein visibility, not only anatomy.** On the check sheet of Exp4/Exp5 the fine level traces the areole network where the image is sharp and contrasty, and leaves blotchy or blurred areas untraced. Exp5 disks read about three times the Exp4 value (median 101 against 37). Assumed, not checked: focus or scan sharpness differs between experiments. So compare within an experiment, and keep the experiment as a stratum.
- **The major-vein call is unreliable.** On the same sheet the red marks often sit on the disk edge or on dark patches, and clearly visible main veins are missed. Use `vein_len` and `vein_frac`; treat `major_*` as rough.
- Disks with a small usable area are skipped (20 of 606 first-scan disks in Exp4/Exp5).
- The adjustment is linear in the vein traits.

## Check of the scripts (11 Dec 2026)

`vein_traits.py` with the Exp4/Exp5 levels reproduces the table of 1 Dec (`Exp5_analysis/leaf_traits/leaf_traits_0dpi.csv`) exactly: 541 disks, largest difference 0 in every trait. Output in `Exp5_analysis/vein_skill_check_2026-12-11/`. `vein_adjust.py` was run once on Exp5 (numbers above); it is a new, general version of the adjustment, not a byte copy of the 1 Dec scripts. `vein_pixel_mask.py` holds the two rules used on 10 Dec; the function was not rerun against those outputs.

Original scripts, for the record: `Exp5_analysis/exp45_leaf_veins.py`, `exp45_vein_adjusted*.py`, `sKarad_veins_2026-12-10/sk_veins.py`, `Exp{4,5}_analysis/browning_edge_2026-12-08/edge_profiles_vein.py`.

# Exp5 · grapevine × powdery mildew · HyperBird leaf-disk analysis

Code for the Exp5 (`Exp5_11102026`) leaf-disk assay, analysed together with its repeat Exp4 (`Exp4_11032026`, pipeline at the
repository root). Five grape accessions (Karadzhandal, LateVavilov, OlmoO35-11, SochalKaraKash, and Chardonnay as the susceptible
control) × 7 *Erysiphe necator* isolates, about 300 disks per experiment. Disks were scanned with HyperBird V2 (400–900 nm) at
0, 1, 2, 3 and 6 dpi (0 dpi is taken shortly **after** inoculation) and imaged with BlackBird daily from 1 to 10 dpi.

**Question:** on resistant accessions, which spectral changes go with a successful defence and which with disease, and when do they appear?

The full method, with the reasoning behind every step, is in [`METHODS_REPORT.html`](METHODS_REPORT.html) (download and open in a browser).

## Stages

| Folder | Stage | Scripts |
|---|---|---|
| [`00_core_pipeline`](00_core_pipeline/) | Core pipeline (Exp4 pipeline run on Exp5) | 17 |
| [`01_preprocessing`](01_preprocessing/) | Preprocessing: inventory, calibration, masks | 8 |
| [`02_disease_scoring`](02_disease_scoring/) | Disease scoring from BlackBird | 7 |
| [`03_spectral_indices`](03_spectral_indices/) | Spectral indices | 3 |
| [`04_leaf_traits`](04_leaf_traits/) | Leaf traits: vein density at 0 dpi | 2 |
| [`05_defense_vs_disease_screens`](05_defense_vs_disease_screens/) | Defence vs disease screens (earlier analyses) | 22 |
| [`06_genotype_severity`](06_genotype_severity/) | Severity vs spectra within genotype | 7 |
| [`07_vein_normalised`](07_vein_normalised/) | Vein-normalised association (main analysis) | 3 |
| [`08_robustness`](08_robustness/) | Robustness checks | 2 |
| [`09_mycelium_frontier`](09_mycelium_frontier/) | Pixel level: tissue at the mycelium frontier (Exp5) | 13 |
| [`10_pixel_hotspots`](10_pixel_hotspots/) | Pixel level: PRI / PRIn hotspots inside each disk | 9 |

Each folder has its own README listing every script and what it does. Run order:

```
01 preprocessing ─┬─> 03 indices ─────────┐
                  ├─> 04 leaf traits ─────┼─> 06 severity ─> 07 vein-normalised ─> 08 robustness
02 disease scoring┴───────────────────────┘
01 + 02 ─> 09 mycelium frontier          01 + 02 + 04 ─> 10 pixel hotspots
(05 = earlier class-based screens; 00 = the shared Exp4 pipeline, stages 1–11)
```

## Main commands

```sh
# 1  calibration, masks, disk spectra (about 3 min per cube; resumable)
python batch_spectra.py DATA_ROOT inventory_exp5.csv batch_v1
# 2  BlackBird tables, 3  indices
python 00_core_pipeline/02_blackbird.py HYPHAE.xlsx SPORES.xlsx results/blackbird
python 00_core_pipeline/05_indices.py results/pixel
# 4  vein density at 0 dpi
python exp45_leaf_veins.py leaf_traits
# 7  vein-normalised association, per day / change from 0 / consecutive, then per experiment
python exp45_vein_adjusted_days.py vein_adjusted
python exp45_vein_adjusted_byexp.py vein_adjusted
# 8  robustness: disease timing, lesion-free rerun
python exp45_progress_compare.py progress_compare
python build_green_roots.py green_roots && ROOTS=green python exp45_vein_adjusted_days.py vein_adjusted_green
# 10 per-pixel PRI / PRIn (both experiments, 0–2 dpi, about 8 h), then statistics
sh pixel_pri/run.sh && python exp45_pixel_pri_stats.py
```

## Setup

```sh
python3.13 -m venv ~/.venvs/hb && ~/.venvs/hb/bin/pip install -r requirements.txt
sh setup_workdir.sh /path/to/Exp5_analysis      # links every stage's scripts into one working folder
```

The scripts were run from one flat working folder (`analysis/Exp5_analysis`): they import each other by module name,
some load `exp45_genotype_perday.py` by path, and data locations are set near the top of each script. `setup_workdir.sh`
recreates that layout with symbolic links, so the stage folders here stay the single copy of the code.

Paths in the code are placeholders. Replace them with your own locations once, from this folder:

```sh
grep -rl "/path/to/" . | xargs sed -i '' -e 's#/path/to/analysis#/your/analysis/folder#g' -e 's#/path/to/raw_data#/your/raw/data#g'
```

- `/path/to/analysis`: the analysis folder holding `Exp4_analysis/`, `Exp5_analysis/` (the working folder) and `sKarad_analysis/` (BlackBird model).
- `/path/to/raw_data`: the raw data folder holding `Exp4_11032026/`, `Exp5_11102026/` (HyperBird day folders) and `BlackBird/`.
(On Linux use `sed -i` without the `''`.)

## Data (not in this repository)

- Raw HyperBird cubes: ENVI, BIP, 2180 × 2180 px × 950 bands, 12-bit, about 9 GB each, with `001_black` / `002_white` references per day folder.
- BlackBird images and the two scoring workbooks (`Hyphal2019Net2`, `SporeNet3`).
- Sample names `<id>_<Accession>_<Leaf#>_<Isolate>`; the id is the scan position and links a disk across days and to BlackBird.

## Definitions used throughout

- **Severity index**: per-disk slope of BlackBird hyphae % over 1–10 dpi (% per day).
- **Vein density** (`vein_len`): vein skeleton length per 1000 px on the 0 dpi NDVI map.
- **Vein-normalised**: feature and severity both residualised on isolate + vein density within genotype × experiment (partial Spearman).
- **Replicated**: p < 0.05 with the same sign in both experiments. Stouffer z combines the 4 resistant genotypes; BH-FDR within column.
- **PRI** = (R570 − R531)/(R570 + R531), ±5 nm windows (opposite sign to HyperBird's PRI); **PRIn** = PRI / (RDVI · R700/R670).

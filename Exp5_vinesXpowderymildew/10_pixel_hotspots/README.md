# 10_pixel_hotspots · Pixel level: PRI / PRIn hotspots inside each disk

From the raw cubes, exact PRI bands (+-5 nm at 531/570) and companions per pixel; per-disk spread, percentiles and local hotspots (> 3 robust SD from a Gaussian local mean). Tested against severity with the same vein-normalised statistics. `_loose` = 40 % off-angle mask, `_nofilter` = no lesion / off-angle mask (example maps).


| Script | Purpose |
|---|---|
| `chain_loose.sh` | Start run_loose.sh once the strict run (run.sh) has finished. |
| `exp45_pixel_pri.py` | Pixel-by-pixel PRI / PRIn (and a few companions) inside each disk, from the raw cubes: within-disk spread and local hotspots. |
| `exp45_pixel_pri_diskmaps.py` | PRIn on the disk at 0 dpi: the least vs most diseased disk per genotype (severity adjusted for isolate + vein density). |
| `exp45_pixel_pri_diskmaps_nofilter.py` | UNFILTERED version (lesion and off-angle pixels kept; their masks outlined). PRIn on the disk at 0 dpi: the least vs most diseased disk per genotype (severity adjusted for isolate + vein density). |
| `exp45_pixel_pri_loose.py` | LOOSE OFF-ANGLE variant: off-angle = NIR plateau (780-900 nm) > 40% from the disk median (batch masks use 20%). |
| `exp45_pixel_pri_nofilter.py` | UNFILTERED variant (disk & core only; lesion and off-angle pixels kept), for a list of keys (argv 7). |
| `exp45_pixel_pri_stats.py` | Per-pixel PRI / PRIn hotspots (exp45_pixel_pri.py) vs the severity index, after vein normalisation. |
| `run.sh` | Per-pixel PRI/PRIn hotspots, 0 -> 1 -> 2 dpi, both experiments. Resumable (finished cubes are skipped). |
| `run_loose.sh` | Per-pixel PRI/PRIn hotspots with the loose (40%) off-angle filter, 0 -> 1 -> 2 dpi, both experiments. Resumable. |

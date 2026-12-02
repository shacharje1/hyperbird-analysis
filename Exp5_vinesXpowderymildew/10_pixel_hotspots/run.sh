#!/bin/sh
# Per-pixel PRI/PRIn hotspots, 0 -> 1 -> 2 dpi, both experiments. Resumable (finished cubes are skipped).
cd /path/to/analysis/Exp5_analysis
PY=~/.venvs/hb/bin/python
for D in 0 1 2; do
  $PY exp45_pixel_pri.py Exp5 /path/to/raw_data/Exp5_11102026 batch_v1 pixel_pri/Exp5 $D 3
  $PY exp45_pixel_pri.py Exp4 /path/to/raw_data/Exp4_11032026 ../Exp4_analysis/batch_v1 pixel_pri/Exp4 $D 3
done
echo ALLDONE

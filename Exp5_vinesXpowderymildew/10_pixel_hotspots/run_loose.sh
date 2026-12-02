#!/bin/sh
# Per-pixel PRI/PRIn hotspots with the loose (40%) off-angle filter, 0 -> 1 -> 2 dpi, both experiments. Resumable.
cd /path/to/analysis/Exp5_analysis
PY=~/.venvs/hb/bin/python
for D in 0 1 2; do
  $PY exp45_pixel_pri_loose.py Exp5 /path/to/raw_data/Exp5_11102026 batch_v1 pixel_pri_off40/Exp5 $D 3
  $PY exp45_pixel_pri_loose.py Exp4 /path/to/raw_data/Exp4_11032026 ../Exp4_analysis/batch_v1 pixel_pri_off40/Exp4 $D 3
done
echo ALLDONE

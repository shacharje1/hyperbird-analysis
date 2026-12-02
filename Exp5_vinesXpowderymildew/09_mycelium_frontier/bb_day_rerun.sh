#!/bin/zsh
cd /path/to/analysis/Exp5_analysis
until grep -q "ADD DONE" bb_align/add_new.log; do sleep 60; done
rm -rf bb_align/day/zones_per_cube bb_align/day/zones.csv
~/.venvs/hb/bin/python -W ignore bb_hb_zones_day.py bb_align/pixels bb_align/bbmaps bb_align/reg bb_align/day/zones.csv 6 > bb_align/day/zones.log 2>&1
echo DAY DONE >> bb_align/day/zones.log

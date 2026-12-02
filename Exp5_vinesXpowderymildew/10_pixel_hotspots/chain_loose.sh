#!/bin/sh
# Start run_loose.sh once the strict run (run.sh) has finished.
cd /path/to/analysis/Exp5_analysis
while ! grep -q ALLDONE logs/pixel_pri.log; do
  pgrep -f "pixel_pri/run.sh" >/dev/null || break
  sleep 120
done
date; echo "strict run finished, starting loose run"
sh pixel_pri/run_loose.sh > logs/pixel_pri_off40.log 2>&1

#!/bin/zsh
# Rerun every downstream step of the sKarad analysis on one set of disk spectra.
# Usage: ./run_downstream.sh SPECTRA.csv SUMMARY.csv OUTDIR
# Reads only the CSVs (never the cubes). Every step runs at low priority; a failing step is logged and the rest continue.
set -u
SP=$1; SU=$2; OUT=$3
cd "$(dirname "$0")"
PY=".venv/bin/python"; export PYTHONDONTWRITEBYTECODE=1
REN="sKarad REN1 predictions.xlsx"; BG="hb_check/background_rgb.csv"
mkdir -p "$OUT"; LOG="$OUT/run_downstream.log"; : > "$LOG"
step() { local name=$1; shift; print -- "== $name  $(date +%H:%M:%S)" | tee -a "$LOG"
         if nice -n 15 "$@" >> "$LOG" 2>&1; then print -- "   ok" | tee -a "$LOG"; else print -- "   FAILED (see log)" | tee -a "$LOG"; fi; }
step indices            $PY compute_indices.py "$SP" "$SU" "$OUT/indices.csv"
step disease_signature  $PY disease_signature.py "$SP" "$OUT/indices.csv" "$BG" "$REN" "$OUT/disease"
step paired_isolate     $PY paired_isolate.py "$OUT/indices.csv" "$OUT/paired"
step paired_spectra     $PY paired_spectra.py "$SP" "$SU" "$OUT/paired"
step per_vine           $PY per_vine_separation.py "$SP" "$OUT/indices.csv" "$REN" "$OUT/per_vine"
step trend_clusters     $PY trend_clusters.py "$SP" "$OUT/indices.csv" "$REN" "$OUT/trends"
step timing_vs_check    $PY timing_vs_check.py "$OUT/trends"
step trend_indices      $PY trend_indices.py "$OUT/indices.csv" "$OUT/index_trends"
step early_predict      $PY early_predict.py "$SP" "$OUT/indices.csv" "$OUT/disease/disease_score.csv" "$OUT/early"
step group_disks        $PY group_disks.py "$SP" "$OUT/indices.csv" "$OUT/groups"
step group_significance $PY group_significance.py "$SP" "$OUT/indices.csv" "$OUT/groups"
step axis_persistence   $PY axis_persistence.py "$SP" "$OUT/indices.csv" "$OUT/axes"
step continuum_sides    $PY continuum_sides.py "$SP" "$OUT/indices.csv" "$OUT/sides"
step per_index_sides    $PY per_index_sides.py "$OUT/indices.csv" "$OUT/per_index"
step ts_like_summary    $PY ts_like_summary.py "$OUT"
dot_clean -m "$OUT" 2>/dev/null
print -- "== done $(date +%H:%M:%S)" | tee -a "$LOG"
print -- "failed steps: $(grep -c FAILED "$LOG")"

#!/bin/sh
# Link every stage's scripts into one flat working folder, the layout the scripts were run from
# (they import each other by module name and read shared files by path).
# Usage: sh setup_workdir.sh WORKDIR        (e.g. .../analysis/Exp5_analysis)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
W=${1:?usage: sh setup_workdir.sh WORKDIR}
mkdir -p "$W" "$W/pixel_pri"
for d in "$HERE"/0[1-9]_* "$HERE"/10_*; do
  for f in "$d"/*.py "$d"/*.sh "$d"/*.json "$d"/*.mat "$d"/*.pkl; do
    [ -e "$f" ] || continue
    case "$(basename "$f")" in run.sh|run_loose.sh|chain_loose.sh) t="$W/pixel_pri/$(basename "$f")" ;; *) t="$W/$(basename "$f")" ;; esac
    ln -sf "$f" "$t"
  done
done
ln -sfn "$HERE/00_core_pipeline" "$W/exp5_pipeline"
echo "linked into $W (core pipeline as $W/exp5_pipeline)"

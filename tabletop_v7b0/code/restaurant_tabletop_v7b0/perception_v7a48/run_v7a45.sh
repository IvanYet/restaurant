#!/usr/bin/env bash
# v7A.4.5 conservative robustness validation (unmodified v7A.4.4 vision core).
set -eo pipefail
cd "$(dirname "$0")"
KIND="${1:-}"
FLOOR="${V7A45_FLOOR:-config/floor_v7a41_02.json}"
RGB="${V7A45_RGB:-config/empty_table_rgb_v7a41_05.png}"
META="${V7A45_META:-config/empty_table_rgb_v7a41_05.json}"
ANCHOR="${V7A45_ANCHOR:-config/operator_table_anchor_05.json}"
PROBE="${V7A45_PROBE:-config/target_probe_v7a43_05.json}"
case "$KIND" in
 tests)
   python3 -m unittest discover -s tests -q
   ;;
 preview)
   python3 - "$PROBE" "$RGB" <<'PY'
import sys
from probe_v7a43 import preview
print('PREVIEW',preview(sys.argv[1],sys.argv[2],'results/v7a45_probe_preview.png'))
PY
   ;;
 empty|opaque-on-point|transparent-on-point|restored|opaque-away|transparent-away)
   # ROS 2 setup.bash is incompatible with Bash 'set -u': deliberately avoid it.
   if [[ -f /opt/ros/humble/setup.bash ]];then source /opt/ros/humble/setup.bash;fi
   if [[ -f "$HOME/venvs/restaurant-vision/bin/activate" ]];then source "$HOME/venvs/restaurant-vision/bin/activate";fi
   for f in "$FLOOR" "$RGB" "$META" "$ANCHOR" "$PROBE";do
     if [[ ! -f "$f" ]];then echo "MISSING REFERENCE: $f" >&2;exit 2;fi
   done
   case "$KIND" in
     empty) echo 'EMPTY BASELINE: remove all objects; keep hands outside the camera view.';;
     opaque-on-point) echo 'OCCUPIED: opaque object BASE covers CYAN marker; hands must be out of view.';;
     transparent-on-point) echo 'OCCUPIED: transparent object BASE covers CYAN marker; hands must be out of view.';;
     restored) echo 'RESTORATION: remove object and hands BEFORE starting; record a settled empty table.';;
     *-away) echo 'DIAGNOSTIC ONLY: put object at least 15 cm from cyan point, on tabletop, keeping point uncovered. Do not infer safety.';;
   esac
   echo 'Camera and tabletop must not move; ROS D455 driver must already be running.'
   echo 'Read-only camera-frame processing, no robot navigation or arm control.'
   CHALLENGE="$KIND"
   if [[ "$KIND" = opaque-away || "$KIND" = transparent-away ]];then CHALLENGE=general;fi
   python3 restaurant_tabletop_v7a44.py --ros --mode detect \
      --challenge-scenario "$CHALLENGE" --seconds 35 --max-rate 1.0 \
      --height-min .66 --height-max .82 --stable-frames 4 --pair-max-gap-ms 15 \
      --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
      --table-anchor "$ANCHOR" --target-probe "$PROBE" \
      --save-debug-depth 10 --out "results/v7a45_${KIND}_01" --view
   ;;
 report)
   python3 inspect_v7a45.py --results-root results --settle-frames 5 --optional-only \
      --out results/v7a45_robustness_report.json
   ;;
 audit-v7a44)
   PRIOR="${2:-$HOME/Downloads/restaurant_tabletop_v7a44/results}"
   # Old runs use v7a44_* names; temporary copy-less symlink adapter.
   mkdir -p results/_prior_alias
   for case in empty opaque-on-point transparent-on-point restored; do
     if [[ ! -f "$PRIOR/v7a44_${case}_01/diagnostics.jsonl" ]];then
        echo "MISSING PRIOR TEST: $PRIOR/v7a44_${case}_01" >&2;exit 2
     fi
     ln -sfn "$(realpath "$PRIOR/v7a44_${case}_01")" "results/_prior_alias/v7a45_${case}_01"
   done
   python3 inspect_v7a45.py --results-root results/_prior_alias --settle-frames 5 \
      --out results/v7a45_prior_v7a44_audit.json
   ;;
 pack)
   # No need to repeat the already-uploaded four scenarios: new offset-object
   # recordings are enough for the next diagnostic experiment.
   args=(config results/v7a45_prior_v7a44_audit.json)
   observed=0
   for case in empty opaque-on-point transparent-on-point restored opaque-away transparent-away;do
     if [[ -f "results/v7a45_${case}_01/summary.json" ]];then
       args+=("results/v7a45_${case}_01")
       observed=$((observed+1))
     fi
   done
   if [[ "$observed" -lt 1 ]];then
     echo 'NO NEW RECORDINGS: run opaque-away and/or transparent-away first.' >&2;exit 2
   fi
   bash run_v7a45.sh report
   args+=(results/v7a45_robustness_report.json)
   if [[ -f results/v7a45_probe_preview.png ]];then args+=(results/v7a45_probe_preview.png);fi
   zip -qr "$HOME/Downloads/v7a45_robustness_debug.zip" "${args[@]}"
   echo "SAVED $HOME/Downloads/v7a45_robustness_debug.zip"
   ;;
 *)
   echo 'Usage: bash run_v7a45.sh {tests|preview|empty|opaque-on-point|transparent-on-point|restored|opaque-away|transparent-away|report|audit-v7a44|pack}' >&2;exit 2
   ;;
esac

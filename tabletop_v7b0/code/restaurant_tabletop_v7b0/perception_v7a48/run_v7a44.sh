#!/usr/bin/env bash
# v7A.4.4 fixed-camera vision-only bottle-on-reference-point challenge.
set -eo pipefail
cd "$(dirname "$0")"
KIND="${1:-}"
FLOOR="${V7A44_FLOOR:-config/floor_v7a41_02.json}"
RGB="${V7A44_RGB:-config/empty_table_rgb_v7a41_05.png}"
META="${V7A44_META:-config/empty_table_rgb_v7a41_05.json}"
ANCHOR="${V7A44_ANCHOR:-config/operator_table_anchor_05.json}"
PROBE="${V7A44_PROBE:-config/target_probe_v7a43_05.json}"
RECORDED="${V7A44_PREVIOUS_RESULTS:-$HOME/Downloads/restaurant_tabletop_v7a43/results}"
case "$KIND" in
 tests)
   python3 -m unittest discover -s tests -q
   ;;
 preview)
   python3 - "$PROBE" "$ANCHOR" "$FLOOR" "$META" "$RGB" <<'PY'
import sys
from probe_v7a43 import load_probe,preview
p=load_probe(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4]);print('PROBE_PIXEL',p['reference_pixel_xy'])
print(preview(sys.argv[1],sys.argv[5],'results/v7a44_probe_preview.png'))
PY
   ;;
 replay)
   python3 replay_v7a44_on_point.py --recording-root "$RECORDED" --config-dir config \
      --out results/v7a44_previous_40frame_replay.json
   ;;
 empty|opaque-on-point|transparent-on-point|restored)
   # ROS Humble's setup.bash may reference unset variables; DON'T enable `set -u`.
   if [[ -f /opt/ros/humble/setup.bash ]]; then source /opt/ros/humble/setup.bash; fi
   if [[ -f "$HOME/venvs/restaurant-vision/bin/activate" ]]; then source "$HOME/venvs/restaurant-vision/bin/activate"; fi
   for f in "$FLOOR" "$RGB" "$META" "$ANCHOR" "$PROBE"; do
     if [[ ! -f "$f" ]]; then echo "Missing required reference: $f" >&2;exit 2;fi
   done
   if [[ "$KIND" = opaque-on-point || "$KIND" = transparent-on-point ]]; then
     echo 'Operator check: Put bottle BASE directly on the CYAN target. Do not leave hand in view.'
   else
     echo 'Operator check: Entire table EMPTY, camera fixed and ambient lighting unchanged.'
   fi
   echo 'D455 driver must already be running; ONLY camera-frame diagnostics, NO ARM / NAV.'
   python3 restaurant_tabletop_v7a44.py \
     --ros --mode detect --challenge-scenario "$KIND" \
     --seconds 35 --max-rate 1.0 --height-min .66 --height-max .82 \
     --stable-frames 4 --pair-max-gap-ms 15 \
     --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
     --table-anchor "$ANCHOR" --target-probe "$PROBE" \
     --save-debug-depth 10 --out "results/v7a44_${KIND}_01" --view
   python3 inspect_probe_v7a44.py "results/v7a44_${KIND}_01" --scenario "$KIND" --probe "$PROBE"
   ;;
 report)
   mkdir -p results
   python3 - "$PROBE" <<'PY'
from pathlib import Path
from inspect_probe_v7a44 import inspect
import json,sys
p=sys.argv[1];out={}
for case in ('empty','opaque-on-point','transparent-on-point','restored'):
 out[case]=inspect('results/v7a44_'+case+'_01',case,p)
 print(case,':',out[case]['assessment'], 'probe',out[case]['probe_rejected_frames'],'/',out[case]['probe_evaluated_frames'])
Path('results/v7a44_four_scenario_report.json').write_text(json.dumps(out,indent=2)+'\n')
print('SAVED results/v7a44_four_scenario_report.json')
PY
   ;;
 pack)
   for kind in empty opaque-on-point transparent-on-point restored; do
     if [[ ! -f "results/v7a44_${kind}_01/summary.json" ]]; then
       echo "Missing results/v7a44_${kind}_01/summary.json; run all tests first" >&2;exit 2;fi
   done
   bash run_v7a44.sh report
   zip -qr "$HOME/Downloads/v7a44_on_point_debug.zip" \
     config results/v7a44_empty_01 results/v7a44_opaque-on-point_01 \
     results/v7a44_transparent-on-point_01 results/v7a44_restored_01 \
     results/v7a44_four_scenario_report.json
   echo "SAVED $HOME/Downloads/v7a44_on_point_debug.zip"
   ;;
 *)
   echo 'Usage: bash run_v7a44.sh {tests|preview|replay|empty|opaque-on-point|transparent-on-point|restored|report|pack}' >&2
   exit 2
   ;;
esac

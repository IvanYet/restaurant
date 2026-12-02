#!/usr/bin/env bash
# v7A.4.6 alternate-point challenge on untouched v7A.4.4 geometry/obstacle logic.
set -eo pipefail
cd "$(dirname "$0")"
ACTION="${1:-}"
FLOOR="config/floor_v7a41_02.json"
RGB="config/empty_table_rgb_v7a41_05.png"
META="config/empty_table_rgb_v7a41_05.json"
ANCHOR="config/operator_table_anchor_05.json"
PROBE="config/alternate_probe_v7a46_05.json"
case "$ACTION" in
 tests)
   python3 -m unittest discover -s tests -q
   ;;
 check)
   python3 alternate_probe_v7a46.py --mode check
   ;;
 preview)
   python3 alternate_probe_v7a46.py --mode preview
   echo 'OPEN: results/v7a46_alternate_target_preview.png'
   ;;
 empty|opaque-on-point|transparent-on-point|restored)
   # ROS Humble setup requires no 'set -u'.
   if [[ -f /opt/ros/humble/setup.bash ]];then source /opt/ros/humble/setup.bash;fi
   if [[ -f "$HOME/venvs/restaurant-vision/bin/activate" ]];then source "$HOME/venvs/restaurant-vision/bin/activate";fi
   for path in "$FLOOR" "$RGB" "$META" "$ANCHOR" "$PROBE"; do
      if [[ ! -f "$path" ]]; then echo "MISSING: $path" >&2;exit 2;fi
   done
   case "$ACTION" in
     empty) echo 'EMPTY: table entirely empty; verify NEW target (right-side cyan cross) is eligible.';;
     opaque-on-point) echo 'OPAQUE: place bottle BASE directly on NEW cyan cross, hands out before recording.';;
     transparent-on-point) echo 'TRANSPARENT: place bottle BASE directly on NEW cyan cross, hands out before recording.';;
     restored) echo 'RESTORED: remove object AND hands completely BEFORE starting recording.';;
   esac
   echo 'D455 driver must already be running. Camera/table must stay fixed; NO ARM OR NAV.'
   python3 restaurant_tabletop_v7a44.py --ros --mode detect \
     --challenge-scenario "$ACTION" --seconds 35 --max-rate 1.0 \
     --height-min .66 --height-max .82 --stable-frames 4 --pair-max-gap-ms 15 \
     --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
     --table-anchor "$ANCHOR" --target-probe "$PROBE" \
     --save-debug-depth 10 --out "results/v7a46_${ACTION}_01" --view
   ;;
 report)
   python3 inspect_v7a46.py
   ;;
 pack)
   for case in empty opaque-on-point transparent-on-point restored; do
     [[ -f "results/v7a46_${case}_01/summary.json" ]] || { echo "MISSING results/v7a46_${case}_01" >&2;exit 2;}
   done
   bash run_v7a46.sh report
   zip -qr "$HOME/Downloads/v7a46_second_point_debug.zip" \
      config/floor_v7a41_02.json config/operator_table_anchor_05.json \
      config/empty_table_rgb_v7a41_05.png config/empty_table_rgb_v7a41_05.json \
      config/target_probe_v7a43_05.json config/alternate_probe_v7a46_05.json \
      results/v7a46_alternate_empty_replay.json \
      results/v7a46_alternate_target_preview.png \
      results/v7a46_empty_01 results/v7a46_opaque-on-point_01 \
      results/v7a46_transparent-on-point_01 results/v7a46_restored_01 \
      results/v7a46_second_point_report.json
   echo 'SAVED' "$HOME/Downloads/v7a46_second_point_debug.zip"
   ;;
 *) echo 'Usage: bash run_v7a46.sh {tests|check|preview|empty|opaque-on-point|transparent-on-point|restored|report|pack}' >&2;exit 2;;
esac

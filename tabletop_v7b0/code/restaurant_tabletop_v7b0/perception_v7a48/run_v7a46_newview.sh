#!/usr/bin/env bash
# v7A.4.6 new-camera-view rebuild & live second-point tests
# Important: ROS humble setup fails when source is used with Bash set -u.
set -eo pipefail
cd "$(dirname "$0")"
ACTION="${1:-}"
FLOOR="config/floor_v7a46_new.json"
RGB="config/empty_table_v7a46_new.png"
META="config/empty_table_v7a46_new.json"
ANCHOR="config/operator_table_anchor_v7a46_new.json"
BOOT="config/bootstrap_probe_v7a46_new.json"
MAIN="config/target_probe_v7a46_new.json"
SECOND="config/alternate_probe_v7a46_new.json"
if [[ "$ACTION" != "tests" ]]; then
  for f in "$FLOOR" "$RGB" "$META"; do
    if [[ ! -f "$f" ]];then echo "MISSING NEW-VIEW FILE: $f" >&2;exit 2;fi
  done
fi
case "$ACTION" in
 tests)
   python3 -m unittest discover -s tests -q;;
 preview-anchor)
   python3 rebase_newview_v7a46.py preview-anchor
   echo 'OPEN: results/v7a46_new_anchor_selection_preview.png';;
 make-anchor)
   echo 'Only continue if you visually verified green rectangle is the REAL table in preview.'
   python3 rebase_newview_v7a46.py make-anchor --confirm-table;;
 make-bootstrap)
   [[ -f "$ANCHOR" ]] || { echo "MISSING anchor $ANCHOR" >&2;exit 2;}
   python3 rebase_newview_v7a46.py make-bootstrap;;
 anchor-baseline)
   [[ -f "$BOOT" ]] || { echo "MISSING bootstrap probe $BOOT; run make-bootstrap first" >&2;exit 2;}
   [[ -f "$ANCHOR" ]] || { echo "MISSING anchor $ANCHOR" >&2;exit 2;}
   if [[ -f /opt/ros/humble/setup.bash ]];then source /opt/ros/humble/setup.bash;fi
   if [[ -f "$HOME/venvs/restaurant-vision/bin/activate" ]];then source "$HOME/venvs/restaurant-vision/bin/activate";fi
   echo 'EMPTY tabletop, hands out. D455 ROS driver must already be running.'
   python3 restaurant_tabletop_v7a44.py --ros --mode detect --seconds 35 --max-rate 1.0 \
      --height-min .66 --height-max .82 --stable-frames 4 --pair-max-gap-ms 15 \
      --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
      --table-anchor "$ANCHOR" --target-probe "$BOOT" --save-debug-depth 10 --out results/v7a46_new_anchored_baseline --view;;
 make-main-probe)
   python3 rebase_newview_v7a46.py make-main-probe;;
 choose-alternate)
   python3 rebase_newview_v7a46.py choose-alternate;;
 empty|opaque-on-point|transparent-on-point|restored)
   for f in "$ANCHOR" "$MAIN" "$SECOND";do
      [[ -f "$f" ]] || { echo "MISSING new-view target $f; do NOT reuse old _05 files" >&2;exit 2;}
   done
   if [[ -f /opt/ros/humble/setup.bash ]];then source /opt/ros/humble/setup.bash;fi
   if [[ -f "$HOME/venvs/restaurant-vision/bin/activate" ]];then source "$HOME/venvs/restaurant-vision/bin/activate";fi
   case "$ACTION" in
      empty) echo 'EMPTY tabletop. NEW cyan target must show eligible.';;
      opaque-on-point) echo 'OPAQUE bottle BASE on NEW cyan target; hands out before test.';;
      transparent-on-point) echo 'TRANSPARENT bottle BASE on NEW cyan target; hands out.';;
      restored) echo 'REMOVE bottle AND hands completely BEFORE start.';;
   esac
   python3 restaurant_tabletop_v7a44.py --ros --mode detect \
       --challenge-scenario "$ACTION" --seconds 35 --max-rate 1.0 \
       --height-min .66 --height-max .82 --stable-frames 4 --pair-max-gap-ms 15 \
       --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
       --table-anchor "$ANCHOR" --target-probe "$SECOND" \
       --save-debug-depth 10 --out "results/v7a46_${ACTION}_01" --view;;
 report)
   python3 inspect_v7a46.py;;
 pack)
   for case in empty opaque-on-point transparent-on-point restored;do
      [[ -f "results/v7a46_${case}_01/summary.json" ]] || { echo "MISSING results/v7a46_${case}_01" >&2;exit 2;}
   done
   python3 inspect_v7a46.py
   zip -qr "$HOME/Downloads/v7a46_newview_second_point_debug.zip" \
      "$FLOOR" "$RGB" "$META" "$ANCHOR" "$BOOT" "$MAIN" "$SECOND" \
      results/v7a46_new_empty_baseline results/v7a46_new_anchored_baseline \
      results/v7a46_new_anchor_selection_preview.png \n      results/v7a46_new_bootstrap_preview.png \n      results/v7a46_new_bootstrap_empty_replay.json \
      results/v7a46_new_original_target_preview.png \
      results/v7a46_new_alternate_empty_replay.json \
      results/v7a46_new_alternate_target_preview.png \
      results/v7a46_empty_01 results/v7a46_opaque-on-point_01 \
      results/v7a46_transparent-on-point_01 results/v7a46_restored_01 \
      results/v7a46_second_point_report.json
   echo "SAVED $HOME/Downloads/v7a46_newview_second_point_debug.zip";;
 *) echo 'Usage: bash run_v7a46_newview.sh {tests|preview-anchor|make-anchor|make-bootstrap|anchor-baseline|make-main-probe|choose-alternate|empty|opaque-on-point|transparent-on-point|restored|report|pack}' >&2;exit 2;;
esac

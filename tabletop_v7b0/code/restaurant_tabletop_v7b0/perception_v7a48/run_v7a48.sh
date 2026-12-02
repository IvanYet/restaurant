#!/usr/bin/env bash
# v7A.4.8: Read-only replacement third-target challenge. Preserve all earlier data.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
FLOOR=config/floor_v7a46_new.json
RGB=config/empty_table_v7a46_new.png
META=config/empty_table_v7a46_new.json
ANCHOR=config/operator_table_anchor_v7a46_new.json
PROBE=config/third_probe_v7a48_robust.json
CMD="${1:-}"
case "$CMD" in
 tests)
    python3 -m unittest discover -s tests -q
    python3 -m unittest -q test_robust_probe_v7a48.py;;
 audit)
    python3 robust_third_probe_v7a48.py;;
 preview)
    [[ -f results/v7a48_robust_third_preview.png ]] || { echo 'Run audit first';exit 2; }
    echo 'OPEN results/v7a48_robust_third_preview.png';;
 empty|opaque-on-point|transparent-on-point|restored)
    for p in "$FLOOR" "$RGB" "$META" "$ANCHOR" "$PROBE"; do
       [[ -f "$p" ]] || { echo "MISSING $p: run audit" >&2;exit 2; }
    done
    [[ -f /opt/ros/humble/setup.bash ]] && source /opt/ros/humble/setup.bash
    [[ -f "$HOME/venvs/restaurant-vision/bin/activate" ]] && source "$HOME/venvs/restaurant-vision/bin/activate"
    case "$CMD" in
      empty) echo 'EMPTY: leave table empty, verify candidate cyan target';;
      opaque-on-point) echo 'OPAQUE: bottle BASE directly covers NEW cyan target, remove hands';;
      transparent-on-point) echo 'TRANSPARENT: bottle BASE on SAME cyan target, remove hands';;
      restored) echo 'RESTORED: remove both bottle and hand BEFORE starting';;
    esac
    OUT="results/v7a48_${CMD}_01"
    [[ ! -e "$OUT" ]] || { echo "REFUSING_TO_OVERWRITE $OUT" >&2;exit 2; }
    echo 'D455 fixed in previously calibrated pose, ROS driver running. NO arm/navigation commands.'
    python3 restaurant_tabletop_v7a44.py --ros --mode detect \
      --challenge-scenario "$CMD" --seconds 35 --max-rate 1.0 \
      --height-min .66 --height-max .82 --stable-frames 4 --pair-max-gap-ms 15 \
      --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
      --table-anchor "$ANCHOR" --target-probe "$PROBE" \
      --save-debug-depth 10 --out "$OUT" --view;;
 report) python3 inspect_v7a48.py;;
 pack)
    for x in empty opaque-on-point transparent-on-point restored; do
        [[ -f results/v7a48_${x}_01/summary.json ]] || { echo "MISSING $x" >&2;exit 2; }
    done
    python3 inspect_v7a48.py
    zip -qr "$HOME/Downloads/v7a48_robust_third_debug.zip" \
      "$FLOOR" "$RGB" "$META" "$ANCHOR" "$PROBE" \
      results/v7a48_crossrun_candidate_audit.json \
      results/v7a48_robust_third_preview.png \
      results/v7a48_empty_01 results/v7a48_opaque-on-point_01 \
      results/v7a48_transparent-on-point_01 results/v7a48_restored_01 \
      results/v7a48_report.json
    echo "SAVED $HOME/Downloads/v7a48_robust_third_debug.zip";;
 *) echo 'Usage: bash run_v7a48.sh {tests|audit|preview|empty|opaque-on-point|transparent-on-point|restored|report|pack}' >&2;exit 2;;
esac

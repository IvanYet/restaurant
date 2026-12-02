#!/usr/bin/env bash
# v7A.4.7: offline sampled-coverage + OPTIONAL third-point live challenge.
# Never set -u before sourcing ROS 2 Humble's setup.bash.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
FLOOR=config/floor_v7a46_new.json
RGB=config/empty_table_v7a46_new.png
META=config/empty_table_v7a46_new.json
ANCHOR=config/operator_table_anchor_v7a46_new.json
THIRD=results/v7a47_proposed_third_probe.json
ACTION="${1:-}"
case "$ACTION" in
  tests)
    python3 -m unittest discover -s tests -q
    python3 -m unittest -q test_workspace_audit_v7a47.py ;;
  audit)
    python3 workspace_audit_v7a47.py ;;
  preview)
    test -f results/v7a47_workspace_sample_grid.png || { echo "Run: bash run_v7a47.sh audit first"; exit 2; }
    echo "OPEN: results/v7a47_workspace_sample_grid.png" ;;
  report)
    python3 - <<'PY'
import json
p='results/v7a47_workspace_audit.json'
a=json.load(open(p))
print('SAMPLED_POINT_RESULTS', a['sampled_points_passing_90pct'],'/',a['sample_count'])
print('THIRD_POINT_CANDIDATES',a['candidate_third_points_separated_11cm'])
print('RECOMMENDATION',a['recommended_third_point'])
print('READ_ONLY',a['status'])
PY
    ;;
  third-empty|third-opaque-on-point|third-transparent-on-point|third-restored)
    for p in "$FLOOR" "$RGB" "$META" "$ANCHOR" "$THIRD";do
      [[ -f "$p" ]] || { echo "MISSING $p; audit first" >&2;exit 2; }
    done
    [[ -f /opt/ros/humble/setup.bash ]] && source /opt/ros/humble/setup.bash
    [[ -f "$HOME/venvs/restaurant-vision/bin/activate" ]] && source "$HOME/venvs/restaurant-vision/bin/activate"
    case "$ACTION" in
      third-empty) CASE=empty; echo "EMPTY table; THIRD MAGENTA in preview becomes CYAN on live overlay.";;
      third-opaque-on-point) CASE=opaque-on-point; echo "OPAQUE bottle BASE on third-point CYAN marker; keep hands out.";;
      third-transparent-on-point) CASE=transparent-on-point; echo "TRANSPARENT bottle BASE on third-point CYAN marker; keep hands out.";;
      third-restored) CASE=restored; echo "REMOVE bottle and hands completely before recording.";;
    esac
    TARGET="results/v7a47_third_${CASE}_01"
    [[ ! -e "$TARGET" ]] || { echo "REFUSING_TO_OVERWRITE $TARGET" >&2;exit 2; }
    echo "NO ARM/NAV COMMANDS; CAMERA MUST NOT HAVE MOVED SINCE NEW-VIEW CALIBRATION."
    python3 restaurant_tabletop_v7a44.py --ros --mode detect \
      --challenge-scenario "$CASE" --seconds 35 --max-rate 1.0 \
      --height-min .66 --height-max .82 --stable-frames 4 --pair-max-gap-ms 15 \
      --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
      --table-anchor "$ANCHOR" --target-probe "$THIRD" \
      --save-debug-depth 10 --out "$TARGET" --view;;
  third-report)
    python3 inspect_v7a47.py;;
  third-pack)
    for case in empty opaque-on-point transparent-on-point restored;do
      [[ -f "results/v7a47_third_${case}_01/summary.json" ]] || { echo "MISSING third_${case} recording" >&2;exit 2; }
    done
    python3 inspect_v7a47.py
    zip -qr "$HOME/Downloads/v7a47_third_point_debug.zip" \
      "$FLOOR" "$RGB" "$META" "$ANCHOR" "$THIRD" \
      results/v7a47_workspace_audit.json results/v7a47_workspace_sample_grid.png \
      results/v7a47_third_empty_01 results/v7a47_third_opaque-on-point_01 \
      results/v7a47_third_transparent-on-point_01 results/v7a47_third_restored_01 \
      results/v7a47_third_point_report.json
    echo "SAVED $HOME/Downloads/v7a47_third_point_debug.zip";;
  *) echo "Usage: bash run_v7a47.sh {tests|audit|preview|report|third-empty|third-opaque-on-point|third-transparent-on-point|third-restored|third-report|third-pack}"; exit 2 ;;
esac

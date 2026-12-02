#!/usr/bin/env bash
# Restaurant vision final handoff: read-only camera-frame diagnostics and exports.
set -eo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAIN="$BASE/code/restaurant_tabletop_v7b0"
P="$MAIN/perception_v7a48"
CMD="${1:-help}"
case "$CMD" in
  tests)
    (cd "$MAIN" && python3 -m unittest discover -s tests -q)
    (cd "$P" && python3 -m unittest discover -s tests -q && python3 -m unittest -q test_robust_probe_v7a48.py)
    ;;
  audit|export)
    (cd "$MAIN" && bash run_v7b0.sh "$CMD")
    ;;
  verify)
    python3 "$BASE/bin/verify_handoff.py" "$BASE"
    ;;
  live)
    # D455 ROS2 driver must already be running; camera must match stored calibration/anchor.
    TYPE="${2:-general}"
    case "$TYPE" in
      general|empty|opaque-on-point|transparent-on-point|restored) ;;
      *) echo "Unknown scenario: $TYPE" >&2;exit 2;;
    esac
    for f in config/floor_v7a46_new.json config/empty_table_v7a46_new.png config/empty_table_v7a46_new.json config/operator_table_anchor_v7a46_new.json config/third_probe_v7a48_robust.json; do
      [[ -f "$P/$f" ]] || { echo "MISSING $P/$f" >&2; exit 2; }
    done
    if [[ -f /opt/ros/humble/setup.bash ]];then source /opt/ros/humble/setup.bash;else echo 'ROS 2 Humble not installed' >&2;exit 2;fi
    if [[ -f "$HOME/venvs/restaurant-vision/bin/activate" ]];then source "$HOME/venvs/restaurant-vision/bin/activate";else echo 'Missing restaurant-vision venv' >&2;exit 2;fi
    OUT="results/final_${TYPE}_$(date +%Y%m%d_%H%M%S)_${BASHPID}"
    echo 'READ ONLY: No arm/nav commands. Check fixed D455 view and empty reference before running.'
    echo "Output: $P/$OUT"
    (cd "$P" && python3 restaurant_tabletop_v7a44.py --ros --mode detect \
      --challenge-scenario "$TYPE" --seconds 35 --max-rate 1.0 \
      --height-min .66 --height-max .82 --stable-frames 4 --pair-max-gap-ms 15 \
      --floor-reference config/floor_v7a46_new.json \
      --rgb-reference config/empty_table_v7a46_new.png \
      --rgb-reference-meta config/empty_table_v7a46_new.json \
      --table-anchor config/operator_table_anchor_v7a46_new.json \
      --target-probe config/third_probe_v7a48_robust.json \
      --save-debug-depth 10 --out "$OUT" --view)
    ;;
  help)
    cat <<EOF
Usage: bash bin/restaurant_vision.sh {verify|tests|audit|export|live [general|empty|opaque-on-point|transparent-on-point|restored]}
- verify: check camera-frame CSV, calibration fingerprints and handoff flags.
- tests: offline unit/regression tests (ROS not needed).
- audit/export: regenerate previous-run handoff data (ROS not needed).
- live: READ-ONLY tabletop detector; requires stationary matching D455 calibration and running ROS camera driver.
No robot TF, arm, navigation, grasp, or autonomous table selection is implemented.
EOF
    ;;
  *) echo 'Unknown action; use help' >&2; exit 2;;
esac

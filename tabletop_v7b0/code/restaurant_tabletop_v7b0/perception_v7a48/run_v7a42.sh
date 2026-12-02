#!/usr/bin/env bash
# v7A.4.2 command shortcuts; all camera operations are read-only.
set -euo pipefail
cd "$(dirname "$0")"
KIND="${1:-}"
LEGACY="$HOME/Downloads/restaurant_tabletop_v7a41"
FLOOR="$LEGACY/config/floor_v7a41_02.json"
RGB="$LEGACY/config/empty_table_rgb_v7a41_05.png"
META="$LEGACY/config/empty_table_rgb_v7a41_05.json"
ANCHOR="config/operator_table_anchor_05.json"
case "$KIND" in
  anchor)
    echo 'IMPORTANT: Do not reuse these recordings if the camera/table has moved since _05.'
    echo 'Verify pixel (220,210) lies on the GREEN real tabletop, not the yellow background.'
    python3 make_table_anchor_v7a42.py \
      --empty-samples "$LEGACY/results/v7a41_empty_05/debug_depth" \
      --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
      --target-pixel 220 210 --height-min .66 --height-max .82 --out "$ANCHOR"
    ;;
  replay-empty|replay-opaque|replay-transparent)
    WHICH="${KIND#replay-}"
    python3 replay_v7a42.py \
      --samples "$LEGACY/results/v7a41_${WHICH}_05/debug_depth" \
      --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
      --table-anchor "$ANCHOR" --out "results/v7a42_replay_${WHICH}_01" \
      --height-min .66 --height-max .82
    ;;
  empty|opaque|transparent)
    if [[ ! -f "$ANCHOR" ]]; then
      echo 'Anchor missing: run bash run_v7a42.sh anchor first.' >&2; exit 2
    fi
    if [[ -f /opt/ros/humble/setup.bash ]]; then source /opt/ros/humble/setup.bash; fi
    if [[ -f "$HOME/venvs/restaurant-vision/bin/activate" ]]; then
      source "$HOME/venvs/restaurant-vision/bin/activate"
    fi
    echo 'Fixed D455 required; check object and scene before starting.'
    python3 restaurant_tabletop_v7a42.py \
      --ros --mode detect --seconds 35 --max-rate 1.0 \
      --height-min .66 --height-max .82 --stable-frames 4 --pair-max-gap-ms 15 \
      --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
      --table-anchor "$ANCHOR" --save-debug-depth 10 \
      --out "results/v7a42_${KIND}_01" --view
    python3 inspect_v7a42.py "results/v7a42_${KIND}_01"
    ;;
  tests)
    python3 -m unittest discover -s tests -q
    ;;
  pack)
    for condition in empty opaque transparent; do
      [[ -d "results/v7a42_${condition}_01" ]] || {
        echo "Missing results/v7a42_${condition}_01" >&2; exit 2; }
    done
    mkdir -p results/reference_bundle
    cp -n "$FLOOR" results/reference_bundle/floor_v7a41_02.json
    cp -n "$RGB" results/reference_bundle/empty_table_rgb_v7a41_05.png
    cp -n "$META" results/reference_bundle/empty_table_rgb_v7a41_05.json
    zip -qr "$HOME/Downloads/v7a42_live_test_debug.zip" \
      "$ANCHOR" results/reference_bundle \
      results/v7a42_empty_01 results/v7a42_opaque_01 results/v7a42_transparent_01
    echo 'SAVED' "$HOME/Downloads/v7a42_live_test_debug.zip"
    ;;
  *)
    echo 'Usage: bash run_v7a42.sh {tests|anchor|replay-empty|replay-opaque|replay-transparent|empty|opaque|transparent|pack}' >&2
    exit 2
    ;;
esac

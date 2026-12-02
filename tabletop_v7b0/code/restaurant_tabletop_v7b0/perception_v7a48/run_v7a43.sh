#!/usr/bin/env bash
# Fixed-camera v7A.4.3 challenge. No arm/nav commands are present.
set -eo pipefail
cd "$(dirname "$0")"
KIND="${1:-}"
FLOOR="${V7A43_FLOOR:-config/floor_v7a41_02.json}"
RGB="${V7A43_RGB:-config/empty_table_rgb_v7a41_05.png}"
META="${V7A43_META:-config/empty_table_rgb_v7a41_05.json}"
ANCHOR="${V7A43_ANCHOR:-config/operator_table_anchor_05.json}"
PROBE="${V7A43_PROBE:-config/target_probe_v7a43_05.json}"
case "$KIND" in
  tests)
    python3 -m unittest discover -s tests -q
    ;;
  preview)
    python3 - "$PROBE" "$ANCHOR" "$FLOOR" "$META" "$RGB" <<'PY'
import sys
from probe_v7a43 import load_probe,preview
a=load_probe(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4])
print('PROBE_PIXEL',a['reference_pixel_xy'])
print(preview(sys.argv[1],sys.argv[5],'results/probe_preview.png'))
PY
    ;;
  empty|opaque-on-point|transparent-on-point|restored)
    # Explicitly avoid nounset when sourcing ROS Humble, unlike v7A.4.2.
    if [[ -f /opt/ros/humble/setup.bash ]]; then source /opt/ros/humble/setup.bash; fi
    if [[ -f "$HOME/venvs/restaurant-vision/bin/activate" ]]; then source "$HOME/venvs/restaurant-vision/bin/activate"; fi
    for f in "$FLOOR" "$RGB" "$META" "$ANCHOR" "$PROBE"; do
      if [[ ! -f "$f" ]]; then echo "Missing reference: $f" >&2;exit 2; fi
    done
    if [[ "$KIND" = opaque-on-point || "$KIND" = transparent-on-point ]]; then
      echo 'Place the BOTTLE BASE exactly over the CYAN target marker, not the yellow candidate.'
    else
      echo 'Table must be COMPLETELY EMPTY. Do not move camera or change lighting.'
    fi
    echo 'D455 driver must already be running. Read-only, NO ARM/NAV.'
    python3 restaurant_tabletop_v7a43.py \
      --ros --mode detect --challenge-scenario "$KIND" \
      --seconds 35 --max-rate 1.0 --height-min .66 --height-max .82 \
      --stable-frames 4 --pair-max-gap-ms 15 \
      --floor-reference "$FLOOR" --rgb-reference "$RGB" --rgb-reference-meta "$META" \
      --table-anchor "$ANCHOR" --target-probe "$PROBE" \
      --save-debug-depth 10 --out "results/v7a43_${KIND}_01" --view
    python3 inspect_probe_v7a43.py "results/v7a43_${KIND}_01" --scenario "$KIND" --probe "$PROBE"
    ;;
  report)
    for condition in empty opaque-on-point transparent-on-point restored; do
      python3 inspect_probe_v7a43.py "results/v7a43_${condition}_01" --scenario "$condition" --probe "$PROBE"
    done
    ;;
  pack)
    for condition in empty opaque-on-point transparent-on-point restored; do
      if [[ ! -f "results/v7a43_${condition}_01/summary.json" ]]; then
        echo "Missing completed results/v7a43_${condition}_01" >&2;exit 2;fi
    done
    zip -qr "$HOME/Downloads/v7a43_on_point_challenge_debug.zip" \
        config results/v7a43_empty_01 results/v7a43_opaque-on-point_01 \
        results/v7a43_transparent-on-point_01 results/v7a43_restored_01
    echo "SAVED $HOME/Downloads/v7a43_on_point_challenge_debug.zip"
    ;;
  *)
    echo 'Usage: bash run_v7a43.sh {tests|preview|empty|opaque-on-point|transparent-on-point|restored|report|pack}' >&2
    exit 2
    ;;
esac

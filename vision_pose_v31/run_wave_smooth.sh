#!/usr/bin/env bash
# Smooth live wave detection with skeleton view (v2.1 signal node, GPU).
#   bash run_wave_smooth.sh camera     # terminal 1: D455 at 640x480x30, depth aligned
#   bash run_wave_smooth.sh detect     # terminal 2: pose + wave detector with live view
set -e
source /opt/ros/humble/setup.bash
cd "$(dirname "$0")"
case "${1:-detect}" in
  camera)
    exec ros2 launch realsense2_camera rs_launch.py \
      rgb_camera.color_profile:=640x480x30 depth_module.depth_profile:=640x480x30 \
      align_depth.enable:=true enable_sync:=true \
      rgb_camera.auto_exposure_priority:=false ;;
  detect)
    exec python3 restaurant_signal_node.py --ros --seconds 0 \
      --model ../models/yolo11n-pose.pt --device 0 \
      --stationary-camera --view --out "results/wave_$(date +%H%M%S)" ;;
  *) echo "usage: $0 camera|detect"; exit 1 ;;
esac

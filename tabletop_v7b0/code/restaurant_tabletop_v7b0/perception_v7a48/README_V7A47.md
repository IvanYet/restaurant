# v7A.4.7 — Read-only tabletop sampled-coverage audit

## Purpose

We have validated on-point obstruction at two nearby tabletop positions. The next question is whether *other, separated* portions of the observed tabletop are reliably eligible when empty. This package measures a **coarse grid of camera-frame points** against ten saved synchronized empty-table D455 frames. It does **not** certify a manipulable workspace, define a complete tabletop boundary, or make a dense safety map.

## Source snapshots

The included calibration, RGB reference, anchor, and probes are from the user's Nov 8 2026 **new camera viewpoint**. Ten synchronized saved empty-table RGB/depth NPZ frames are included. The v7A.4.6 perception code is unchanged.

## Quick start on Ubuntu

```bash
cd ~/Downloads
unzip -o restaurant_tabletop_v7a47_sampled_coverage.zip
cd restaurant_tabletop_v7a47
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
bash run_v7a47.sh tests
bash run_v7a47.sh audit
bash run_v7a47.sh report
xdg-open results/v7a47_workspace_sample_grid.png
```

No live ROS driver is needed for these commands. The coverage audit produces:

- `results/v7a47_workspace_audit.json`: every sampled point, accepted fractions, reject reasons, and a proposed third point if one satisfies the tests.
- `results/v7a47_workspace_sample_grid.png`: green/yellow/red empty-table eligibility on the exact static reference view; cyan main, orange second, magenta proposed third.
- `results/v7a47_proposed_third_probe.json`: created **only** if a point at least 11 cm from both prior test points passes 90% of the saved empty frames.

### Operator inspection required

Inspect the RGB view before trying any physical experiment. A mathematically eligible point may still be physically unsuitable for a bottle or robotic manipulation. The table's actual boundaries, arm reach, robot-frame transform, and object dimensions have **not** been established. Do not move the D455 or table after reference capture; if moved, every stored calibration/reference/anchor and candidate is invalid.

### What to do if no third point is found

Do not lower the criteria merely to force a pass. Mount the camera for wider table visibility and better support coverage; then repeat floor and RGB calibration and anchor selection for that **new viewpoint**. Reuse the same audit procedure after collecting new empty depth frames.

### After reviewing the map

A third-point on/off obstacle challenge is appropriate only if a clearly separated point passes saved empty frames **and** the operator confirms its physical placement. Future work should assess object footprints of different sizes, representative table materials/lighting, table motion and calibrated camera-to-robot transformation. Never command the robot arm using this output alone.

## Optional follow-up: real third-point on/off challenge

Run **only** after inspecting the preview and confirming the magenta proposed
point is on the actual tabletop and sufficiently clear physically. It becomes
the cyan active point in the detector view. The main and second reference
points should NOT be covered during these optional tests.

1. Keep the same new-view camera pose. Start the D455 driver in a separate terminal (if not already running):

   ```bash
   source /opt/ros/humble/setup.bash
   ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true enable_sync:=true
   ```

2. In a terminal with ROS Humble + `restaurant-vision` venv already activated:

   ```bash
   cd ~/Downloads/restaurant_tabletop_v7a47
   bash run_v7a47.sh third-empty
   bash run_v7a47.sh third-opaque-on-point
   bash run_v7a47.sh third-transparent-on-point
   bash run_v7a47.sh third-restored
   bash run_v7a47.sh third-report
   bash run_v7a47.sh third-pack
   ```

3. Upload `~/Downloads/v7a47_third_point_debug.zip` for independent analysis.

**Do NOT proceed from the third-empty baseline to bottle tests** if the third
reference point fails more than 10% of evaluated live empty frames, if the
actual magenta marker does not correspond to the tabletop, or if the D455
moved after calibration. A 9/10 offline result is a provisional starting
point, not a guarantee of live stability. The restored run must start only
after the bottle AND hands have been completely removed.

The existing perception pipeline is unchanged. This optional test is another
fixed-view diagnostic, not manipulation-safe clearance, object recognition, or
a camera-to-robot transform.

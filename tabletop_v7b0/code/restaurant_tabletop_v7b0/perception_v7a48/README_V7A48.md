# Restaurant Tabletop v7A.4.8 — Cross-run-robust third point

## Why this version
The v7A.4.7 third probe at pixel `(348,210)` was rejected 7/33 times in the live empty run and 4/34 times after the bottle was removed, while both bottle tests rejected the point 34/34 times. Rejections on empty tables were `PROBE_FAILS_CURRENT_CLEARANCE`, not semantic object detections. The point is too marginal for use as a stable baseline.

**v7A.4.8 does not change the depth, RGB, clearance, or surface-anchor algorithms.** It uses 10 saved synchronized D455 frames from the empty-table run **and** 10 from the restored-table run to rank candidate pixels. The proposed location must pass at least 95% of samples from *each* separate recording and lie at least 12 cm away from both previously tested camera-frame points.

The current package contains the two saved sets of real D455 samples, floor calibration, operator tabletop anchor, and RGB reference from the fixed new camera view. On the included samples it proposes **pixel `(188,200)`**, which passed **10/10 and 10/10** saved empty/restored replay checks and is **14.7 cm** from the nearest existing point. These are offline replay results only.

## Exact steps

**Prerequisite:** D455 is still mounted at exactly the same position and the same table is visible. If it has moved, recalibrate and regenerate references: DO NOT force reuse of this package.

Terminal 1 (if no camera driver is already running):

```bash
source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true enable_sync:=true
```

Terminal 2:

```bash
cd ~/Downloads
unzip -o restaurant_tabletop_v7a48_robust_third.zip
cd restaurant_tabletop_v7a48
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
bash run_v7a48.sh tests
bash run_v7a48.sh audit
bash run_v7a48.sh preview
xdg-open results/v7a48_robust_third_preview.png
```

**Check the preview!** Cyan is the new third test point; red is the previously unsuccessful third point. Verify cyan is physically on the table and is reachable by placing the bottle base there. No arm reachability is implied.

Run one command at a time, changing the scene **before** each recording:

```bash
bash run_v7a48.sh empty
bash run_v7a48.sh opaque-on-point
bash run_v7a48.sh transparent-on-point
bash run_v7a48.sh restored
bash run_v7a48.sh report
bash run_v7a48.sh pack
```

Upload `~/Downloads/v7a48_robust_third_debug.zip` for analysis.

### Acceptance targets
- Matched RGB/depth processed intervals >= 90%.
- Target evaluated on >= 90% of paired frames.
- In the **full** empty and restored recordings, target accepted in >= 90% of evaluated frames.
- In both bottle-present runs, target rejected in >= 90% of evaluated frames.
- Report separately whether a rejection is due to observed support missing, obstacle clearance, or RGB evidence; *do not infer transparent-object identity.*

### Scope and restrictions
All results are vision-only in `camera_color_optical_frame`. There are no arm/navigation commands. The camera is stationary. No robot-to-camera transform, reachable-volume validation, collision check, real object placement, semantic recognition or verified 3D physical table boundary is provided. Passing this experimental challenge does not establish manipulation safety.

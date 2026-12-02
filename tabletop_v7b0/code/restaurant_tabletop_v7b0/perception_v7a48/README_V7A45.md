# Restaurant Vision v7A.4.5 — recovery and off-point robustness validation

This is the **full v7A.4.4 read-only perception code**, with a **new validation/reporting harness**. The geometry, anchor, RGB and candidate-selection algorithms are **unchanged**. Do not claim that this is a new object detector or verified physical placement.

## What the four uploaded v7A.4.4 runs showed

| Run | Paired frames | Original target eligible | Original target rejected |
|---|---:|---:|---:|
| Empty | 34/35 | 34/34 | 0 |
| Opaque bottle covering cyan point | 34/35 | 0/33 | 33/33 |
| Transparent bottle covering cyan point | 34/35 | 0/34 | 34/34 |
| Restored | 34/35 | 30/34 | 4/34 |

The **first frame of the restored run contains the operator's hand removing the bottle**, and the next three assessed frames still failed clearance. The following **30 consecutive evaluations** accepted the original point. The full-run 30/34 is retained—settled results are additional, not a substitute. The transparent bottle was rejected because the target did **not have observed geometric tabletop support**, **not because the RGB system reliably recognized the transparent bottle**. A substantial part of the opaque bottle rejection was also due to the probe no longer being observed as support, not solely foreground obstacle classification.

The archived report `results/v7a45_prior_v7a44_audit.json` is computed from all 35 diagnostics per run. It is included so you can inspect the conclusions without repeating old tests.

## Set up

1. Download/extract the ZIP in `~/Downloads`, then `cd ~/Downloads/restaurant_tabletop_v7a45`.
2. Activate ROS 2 Humble and your `restaurant-vision` environment if not already active.
3. Run `bash run_v7a45.sh tests`. Expected: **182 tests, OK**.
4. Run `bash run_v7a45.sh preview`, then `xdg-open results/v7a45_probe_preview.png` to see the cyan point.
5. Do **not move the camera/table** or change the lighting relative to the included `_05` floor, RGB and anchor references. If the camera moved, you must create a fresh floor, RGB and anchor/probe set before any live test; the supplied references are not transferable. Do not bypass checksum checks.

## Next tests: examine false rejection / over-conservatism

With ROS 2 RealSense driver already running in Terminal 1:

```bash
source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true enable_sync:=true
```

In Terminal 2:

```bash
cd ~/Downloads/restaurant_tabletop_v7a45
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
bash run_v7a45.sh preview
bash run_v7a45.sh opaque-away
bash run_v7a45.sh transparent-away
bash run_v7a45.sh report
bash run_v7a45.sh pack
```

Place the bottle **at least 20 cm away from cyan** (base and entire footprint), for instance on the right side of the observed table, leaving the cyan point fully uncovered. Ensure the bottle itself stays entirely on the table and hands are out of view **before starting** each run. If physically impossible to maintain separation, skip that test; do not invent a placement.

These are **diagnostics**, not tests with guaranteed eligibility: rejecting the original point can be appropriately conservative because RGB changes or uncertain depth could obstruct clear space. Examine the overlays and recorded clearance reasons. The test asks whether the system can distinguish occupied target from an object elsewhere, and whether it retains enough usable area.

If you want another clean restoration run for comparison, put the bottle away, remove your hand **before starting the program**, and use:

```bash
bash run_v7a45.sh restored
```

After both new tests, `bash run_v7a45.sh pack` creates `~/Downloads/v7a45_robustness_debug.zip`. It does not require re-running the four already-recorded scenarios.

## Next engineering milestone

If off-point tests behave reasonably, inspect **safe-space coverage on multiple surfaces/positions** and expand validation to different object geometry and camera viewpoint (with new calibration). After robustness passes, build a **read-only camera-to-robot TF validation interface** (camera 3D point and tabletop plane to robot base; timestamped frames; uncertainty; reject transforms outside freshness limits). Actual arm actuation, gripper placement, collision-checking, segmentation guarantees, and dynamic-camera robustness remain unvalidated.

## Safety and limitations

- `camera_color_optical_frame` measurements only; camera stationary.
- No semantic table recognition, no guaranteed transparent material detection, no collision-checked robot arm pose.
- RGB change masks are **not** semantic segmentation. The transparent bottle can be RGB-invisible.
- Probe rejection by **loss of observed tabletop support** is conservative, but does not prove correct object detection or full obstacle footprint awareness.
- A rejected point must not be treated as reachable in a different coordinate system.
- This package generates **no arm or navigation commands**.

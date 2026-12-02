# Restaurant vision v7B.0 — read-only camera-to-robot handoff preparation

This is **NOT an arm controller**. It contains the unchanged v7A.4.8 vision source (inside `perception_v7a48/`) and a small standard-library-only analysis/export tool for the **actual four-run v7A.4.8 challenge**.

## Verified result from provided recording
- Empty: original cyan point accepted **33/34** paired frames.
- Opaque on point: rejected **33/33 evaluated**, with **1 paired frame not evaluable** due to no geometric support; there were still 34 matched RGB/depth frames.
- Transparent on point: rejected **34/34 evaluated**.
- Restored empty: accepted **34/34**.
- Paired RGB/depth frames: **34/35 in each of four runs**.
- These are *fixed-camera, controlled-scenario, camera-frame geometric checks only*.

## Installation / commands (no ROS needed for this offline step)
```bash
cd ~/Downloads
unzip -o restaurant_tabletop_v7b0_integration_prep.zip
cd restaurant_tabletop_v7b0
python3 -m unittest discover -s tests -v
bash run_v7b0.sh audit
bash run_v7b0.sh export
```
Outputs:
- `results/v7b0_handoff_audit.json` — per-scenario counts and calibration hashes.
- `results/v7b0_camera_observations.csv` — **paired, timestamped optical-frame** observations; **robot_x/y/z deliberately blank**, and all `placement_ready` flags false.

To audit your original ZIP instead:
```bash
python3 integration_v7b0.py audit \
  --input ~/Downloads/v7a48_robust_third_debug.zip \
  --out results/v7b0_original_zip_audit.json
```

## Critical frame contract

- Camera frame from actual logs: `camera_color_optical_frame`.
- ROS optical convention: +X right in image, +Y down, +Z forward.
- Coordinates shown in observations are expressed in **metres**. A `stable_point_camera_m` is **NOT** an arm goal. Timestamp means sensor capture time from logs.
- `surface_height_m` is a floor-referenced estimate, **not Z in camera frame**.
- All previous calibrations become invalid when the D455 moves or is mounted differently.
- The visible green tabletop bbox is an **observed** patch, not verified physical tabletop boundaries.

## Next robot-specific hardware inputs needed
1. Final camera mounting: on robot head/base, or externally stationary? This affects the entire TF chain. Do not apply the old fixed-camera floor/anchor after remounting.
2. Robot base coordinate frame (e.g. `base_link`) and arm-base frame naming, plus robot URDF / TF tree if available.
3. Physically measured or calibrated `T_robot_base_from_camera_color_optical` with mounting ID, method, and measurement uncertainty.
4. Actual arm reachability and inverse-kinematics service, end-effector footprint, collision model, table-to-base location and allowed placement heights. These **have not been provided or validated**.

## Optional mathematical transform preview (advanced, never execute)
A template is included at `config/measured_transform_TEMPLATE_DO_NOT_USE.json`. It is deliberately incomplete and rejected by the converter until populated with genuine *measured and operator-verified* values. We do not invent an identity matrix.

```bash
python3 integration_v7b0.py transform-preview \
  --input validation_data/v7a48 \
  --transform config/YOUR_MEASURED_EXTRINSICS.json \
  --out results/v7b0_transform_math_preview.json
```
Even with a measured extrinsic matrix, the preview is not validated by independent physical-point checks and **never generates an arm command, TF publisher, navigation goal, or trusted placement pose**.

## Safety and scope
No ROS topics are published; no navigation, arm, or grasp commands. The previous tests demonstrate conservative response to objects covering a chosen point. Transparent-object semantic recognition and complete obstacle footprints remain unverified.

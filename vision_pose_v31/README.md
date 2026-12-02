# IMPORTANT: This folder is the v3.1 diagnostic variant. See README_V31.md first. The original documentation below describes the v3 baseline.

# Restaurant Vision v3 — D455 aligned-depth upper-torso localization (read-only)

**Purpose:** Extend the verified Restaurant Signal v2.1 baseline to estimate a *visible upper-torso surface* 3D point from D455 color-aligned depth while preserving the exact v2.1 YOLO11n-Pose model, wave detection, temporary tracklet matching, call logic and ROS events.

**This is not yet an autonomous customer localization, table matching or navigation solution.** A current tracklet does not prove customer identity. Torso surface XYZ is not person body center, foot location, table position, safe approach pose, or map-frame coordinate. **Never feed `/restaurant/customer_depth_observations` into Nav2.** All nodes subscribe and publish diagnostic status only; no motion or arm commands.

## Files

- `restaurant_depth_v3.py` — new ROS 2 RGB + aligned depth diagnostic node.
- `depth_localizer_v3.py` — tested, independent unit-safe image decoding, header matching, 3D deprojection.
- `restaurant_signal_node.py`, `wave_logic_v2.py`, `customer_calls_v2.py` — **byte-for-byte copies of v2.1** for reuse. Run `restaurant_depth_v3.py`, NOT `restaurant_signal_node.py`, to test depth.
- `tests/` — 53 local automated checks: v2.1 regression tests + depth decoding/pairing/geometry cases.

## Hardware and environment

- Ubuntu 22.04 / ROS 2 Humble and running Intel RealSense D455 (same existing process, do **not** launch duplicate cameras).
- Existing `~/venvs/restaurant-vision` (Ultralytics, OpenCV, NumPy) and same model file `~/Downloads/restaurant_vision_v0/yolo11n-pose.pt`.
- Verified ROS2 topic names from the user's machine:

```
RGB:          /camera/camera/color/image_raw
AlignedDepth: /camera/camera/aligned_depth_to_color/image_raw
AlignedInfo:  /camera/camera/aligned_depth_to_color/camera_info
```

**Do not** use `/camera/camera/depth/image_rect_raw` with RGB image pixel coordinates. That is not aligned to color and requires a separate extrinsic transform.

## Step 1: Install and run the unit tests

Download `restaurant_depth_v3.zip` into your Ubuntu `~/Downloads` folder.

```bash
cd ~/Downloads
unzip -o restaurant_depth_v3.zip
cd ~/Downloads/restaurant_depth_v3
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
python -m unittest discover -s tests -v
```

Expected: `Ran 53 tests` and `OK`.

## Step 2: Run 60-second live D455 RGB-D test

With the existing D455 streaming, leave its launch terminal running:

```bash
cd ~/Downloads/restaurant_depth_v3
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
python restaurant_depth_v3.py \
  --ros --seconds 60 \
  --model ~/Downloads/restaurant_vision_v0/yolo11n-pose.pt \
  --device cpu --out results/live_xyz_01 --view \
  --stationary-camera
```

Leave the camera fixed for this initial distance check. `--stationary-camera` enables the v2.1 image-region **review-only** gate for repeated wave calls; this option is **unsafe to assume meaningful when the camera moves**. The depth calculation itself does not require the flag.

Stand or sit in clear view 1–2 metres away; keep shoulders and chest unobstructed. First remain still, then raise your hand and wave once. The preview should show a green box with approximately `T1 HAND_RAISED Z=1.50m X=... Y=...` (numbers are examples ONLY, not guaranteed readings). Green means *valid candidate upper-torso surface depth*; yellow `XYZ INVALID: REASON` means the depth was **not** accepted.

Do not mistake the displayed Z for the distance along the ground to approach the person. It is optical-axis depth to a visible chest patch. `X` is camera right, `Y` is camera down, `Z` is camera forward, all in metres in `camera_color_optical_frame`.

If the viewer cannot open, omit `--view` and read the logs; the rest runs headless. Exit with Ctrl+C or let the 60s end.

## Step 3: Inspect outputs

```bash
cat results/live_xyz_01/depth_summary.json
cat results/live_xyz_01/summary.json
cat results/live_xyz_01/calls.json
```

Read three accepted 3D observations without huge log spam:

```bash
python - <<'PY'
import json
from pathlib import Path
p=Path('results/live_xyz_01/depth_observations.jsonl')
found=0
for line in p.open():
    row=json.loads(line)
    for x in row['people']:
        if x['xyz_valid']:
            print('T',x['tracklet_id'],'state=',x['state'], 'XYZ metres=',x['xyz_camera_m'],
                  'stamp gap ms=',x['depth_color_stamp_delta_ms'],'reason=',x['reason'])
            found+=1
            if found>=3:break
    if found>=3:break
print('Valid observations displayed:',found)
PY
```

ROS diagnostic topic (another terminal):

```bash
source /opt/ros/humble/setup.bash
ros2 topic echo /restaurant/customer_depth_observations
```

This uses `std_msgs/msg/String` with JSON; it is not a stable cross-team ROS interface or a navigation target.

## Step 4: Check actual distance

Set a target (e.g., your upper torso) approximately 1.0 m and then 2.0 m straight in front of the color lens, measured along the camera's forward axis. Record the reported **Z** and compare it with a tape measure. Body shape and where on the chest the sample lands introduce measurement variation. This step checks units and approximate calibration, **not a competition-grade precision guarantee**.

`16UC1` is interpreted with `--depth-scale 0.001` metres per raw unit, a common ROS depth-image convention; if the measured results are systematically scaled incorrectly, investigate the RealSense published units rather than blindly multiplying. `32FC1` is treated as metres. Both encodings and padded image rows are unit-tested. Nonzero supported `plumb_bob`/`rational_polynomial` camera distortion is accounted for. Missing calibration, mismatched frames, unsupported distortion, stale or desynchronized RGB/depth, missing shoulders, sparse/discontinuous/invalid depth => no valid XYZ.

## Diagnostics and rejection reasons

- `rgb_received` and `aligned_depth_received` should be nonzero.
- `rgb_depth_pairs_accepted` measures timestamp/frame-calibration matches; pair matching defaults to a **15 ms maximum** RGB/depth header gap (more conservative than a one-frame gap of ~33 ms).
- `xyz_valid_observations` should be nonzero with a visible person and working depth.
- `xyz_invalid_observations`, `pair_rejection_reasons`, and `xyz_rejection_reasons` explain failed frame matching and rejected torso points separately.
- `NO_CAMERA_INFO` / `STALE_CAMERA_INFO`: calibration missing or not arriving.
- `DEPTH_TIMESTAMP_MISMATCH`: color/depth sample difference >15 ms; diagnose camera synchronization before relaxing.
- `DEPTH_FRAME_OR_SIZE_MISMATCH`, `CALIBRATION_FRAME_OR_SIZE_MISMATCH`: coordinate-system or size mismatch; **do not force**.
- `INSUFFICIENT_VALID_TORSO_DEPTH`: chest patch outside sensor range, occluded, or low-depth coverage.
- `DEPTH_PATCH_DISCONTINUITY`: chest region mixes inconsistent depths (possible background/occluder).
- `STALE_RGB_AFTER_DEPTH`: slow processing; XYZ invalidated.
- One `stale_after_inference` event from a ~1.2s first-frame model warm-up is acceptable if it recovers; recurring stalls need diagnosis.

**Technical boundaries:** The aligned-depth topic alone does not prove pixel-perfect alignment; validate with your own object/geometry test. Intrinsics are checked, but external geometry, SLAM and collision avoidance are not implemented. The multi-person identity problem from v2.1 remains open; depth should not be used to silently merge identities. Sampling one torso patch can return a background surface if the pose projection is wrong, so check the marked pixel and measured Z. ROS 2 camera and YOLO run have not been tested in this external environment; the tests cover local pure logic and a simulated v2.1 inference path.

## Safety / rollback

No existing files under `~/Downloads/restaurant_signal_v2_1` or `~/Desktop/robocup-v1-main` are touched. If v3 fails or slows the camera, stop with Ctrl+C and use the original v2.1 command unchanged. Do not run v2.1 and v3 live simultaneously during performance benchmarking because that doubles inference load.

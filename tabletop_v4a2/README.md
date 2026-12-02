# IMPORTANT v4a.2 UPDATE — LIVE SAME-FRAME ROI SELECTION

The old saved-preview-to-later-live ROI workflow is not valid if the camera moves.
**Use `--select-roi-live --view`** to select directly on the currently displayed
RGB frame. Full instructions: [README_V4A2.md](README_V4A2.md).

---

# NOTE: This folder is v4a.1, a bounded depth-arrival timing fix. See [README_V4A1.md](README_V4A1.md) for exact steps and limitations.

# Restaurant Vision v4a — Table candidate audit (ROS 2 Humble + RealSense D435/D455)

## Purpose and honest scope

- This is the **next isolated experiment**, not a replacement for proven `restaurant_depth_v3`.
- Goal: evaluate whether an **unmodified pretrained YOLO11n COCO dining-table detector** recognizes the tables in an unfamiliar restaurant, and whether the associated **aligned-depth ROI** contains an approximately horizontal plane.
- This version **does not** recognize a particular table reliably, associate people to it, produce a tabletop footprint, or send navigation/placement coordinates. A floor can fit the same horizontal-plane geometry; that case is explicitly covered by tests. The output remains **candidate evidence only**.
- **Never feed `/restaurant/table_candidate_diagnostics` to Nav2 or robot manipulation.** No TF/map/odom transformations, camera height, floor height, safe approach pose, or customer identity is available.
- **Run v4a separately from v3.** Two YOLO models running simultaneously on a CPU-only laptop would not reflect either task's performance under controlled load.
- Stationary or nearly level D435/D455 camera recommended for this first test. Approx-horizontal plane filter uses optical-frame negative Y as approximate up, so larger camera pitch or moving robot can cause false negatives/positives. Do **not** calibrate tilt by guessing; later use known `camera_link -> base_link/map` TF or a measured gravity direction.

## Components

- `restaurant_table_v4.py`: standalone live ROS2 node, latest-frame queue, bounded timestamps, YOLO11n COCO dining-table boxes, aligned depth matching, depth-plane geometric tests, JSONL + debug screenshots.
- `table_geometry_v4.py`: deterministic pure NumPy RANSAC + SVD refit; sample only valid metric depth within a candidate ROI and validate intrinsics. Optional manual ROI to isolate detector vs geometry failures.
- `depth_localizer_v3.py`: **identical** copied v3 depth utilities (matching, validation, decoding), with no edits to v3.
- `restaurant_signal_node.py`, `wave_logic_v2.py`, `customer_calls_v2.py`, `restaurant_depth_v3.py`: **identical** copies of v3 baseline preserved for regression tests; not invoked by the v4a table command.
- `report_v4.py`: summarize detection, plane candidates, errors by 10-second windows.
- `tests/`: existing v3 regression tests plus v4 audit tests.

## Step 1 — extract and activate environment

Download `restaurant_table_v4.zip` into `~/Downloads` and run:

```bash
cd ~/Downloads
unzip -o restaurant_table_v4.zip
cd ~/Downloads/restaurant_table_v4
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
python3 -m unittest discover -s tests -q
```

`OK` is required. No new Python libraries should be necessary if v3 was working (`ultralytics`, `opencv-python`, `numpy`, `rclpy` from ROS).

## Step 2 — make sure one RealSense camera is running

Keep your already working camera session, or launch a single camera with:

```bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true enable_sync:=true
```

Check:

```bash
ros2 topic list -t | grep -E 'color/image_raw|aligned_depth_to_color'
```

Required exact default topics:

- `/camera/camera/color/image_raw`
- `/camera/camera/aligned_depth_to_color/image_raw`
- `/camera/camera/aligned_depth_to_color/camera_info`

If your D435 uses a different namespace, provide `--rgb-topic`, `--depth-topic`, `--info-topic`. Do not use `/camera/camera/depth/image_rect_raw` because it is **not color-aligned**. Depth raw units are assumed to be 1 mm per `16UC1` count; verify at known distance before trusting geometry. Do not assume D435 and D455 intrinsic matrices are interchangeable.

## Step 3 — live 60-second test (pretrained YOLO11n detector)

**Point the camera at a real visible dining table** with some floor and chairs also in view. Make sure the tabletop is not completely hidden. Keep the camera level or slightly tilted down.

```bash
cd ~/Downloads/restaurant_table_v4
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate

python3 restaurant_table_v4.py \
  --ros --seconds 60 --model yolo11n.pt --device cpu \
  --out results/table_live_01 --view
```

On the first launch the separate `yolo11n.pt` detection model may download. `yolo11n-pose.pt` **is not interchangeable** with `yolo11n.pt`. The former detects skeleton poses; the latter detects COCO categories including `dining table`. `yolo11n.pt` is not trained by us.

Displays:

- **No box**: pretrained table detection failed; don't assume geometry is the problem.
- **Yellow box**: 2D table ROI seen; no valid approximate horizontal plane within its depth ROI, with explicit reason.
- **Green box**: a candidate ROI includes an approximately horizontal plane, **NOT** a verified tabletop. It may be the floor or another flat surface.
- Saves `results/table_live_01/previews/*.jpg` even if `--view` is omitted (10 s intervals).
- Publishes `/restaurant/table_candidate_diagnostics` as a JSON string for logging only, no motion commands.

**Never run v3 simultaneously for this initial CPU benchmark.**

## Step 4 — summarize results, then send us the log

```bash
python3 report_v4.py --dir results/table_live_01
cat results/table_live_01/table_summary.json
```

The concise `report_v4.py` output is enough to identify whether the blocker is *2D detection*, *frame synchronization*, or *plane extraction*. Do not automatically increase confidence/sampling thresholds in response to a failure.

## Controlled test: detector false negatives versus geometry failures

If your real table is visibly in the RGB image but YOLO produces **no box**, try a manual ROI on the screen as a diagnostic. First inspect one of `previews/*.jpg` to obtain approximate pixel coordinates. At 1280x720, for example, `300,250,1000,600` is only a sample region; **use your table's actual coordinates**:

```bash
python3 restaurant_table_v4.py \
  --ros --seconds 30 \
  --roi 300,250,1000,600 \
  --out results/table_manual_01 --view
python3 report_v4.py --dir results/table_manual_01
```

The manual ROI mode skips the YOLO model entirely and tests just the depth-plane geometry. Use a tight rectangle **on the actual visible top surface**; avoid filling it with chair, floor or customer. Manual ROI is **not** an autonomous Restaurant solution; it identifies the root cause.

The unique output folders (`table_live_01`, `table_manual_01`, etc.) are important: the v4a live node refuses to overwrite earlier `table_observations.jsonl` logs.

## Optional: 2D-only offline image check

```bash
python3 restaurant_table_v4.py --image /path/to/restaurant_photo.jpg \
  --model yolo11n.pt --device cpu --out results/photo_01
```

This writes `annotated.jpg` and `table_summary.json`; it cannot infer XYZ without aligned depth/calibration. Useful for testing table recognition on unfamiliar images before bringing the robot.

## Minimum evidence before advancing to customer-table association

1. Detect the actual dining table in several visibly different settings; record misses and false positives.
2. For real table ROIs, show the true table surface vs floor in saved previews. The plane-only filter must **not** be considered proof of a tabletop.
3. Confirm RGB/depth pairing and camera-frame XYZ plausibility at stationary known distances.
4. Add floor-plane/calibrated camera orientation and 3D geometric table identity **after** these observations; do not connect to Nav2 or equate person torso XYZ with table approach position.

## Limitations and safety

- `HORIZONTAL_PLANE_HYPOTHESIS_ONLY` means a 3D flat patch with normal near optical-frame up. It does not prove height, tabletop outline, free space, or collision safety.
- Requires approximately level/moderately pitched stationary camera for approximate horizontal-normal test; camera pitch is not measured here.
- YOLO COCO `dining table` has unknown recall on the competition's unrestricted furniture; all zero-ROI results are legitimate evidence to revise approach.
- YOLO can label floors/desks/tables incorrectly; a successful green ROI is a visual cue, **not** a table certified by any training or calibration.
- Plane candidates and X,Y,Z stay in optical camera frame, **never** map-frame waypoints.
- No speech, arm, human guidance, identity tracking or navigation in v4a. Existing v3 remains the tested human-signaling baseline.
- No live D435/D455 or real YOLO benchmark has yet been performed by this package's author; unit and mocked image-mode tests are not field validation.

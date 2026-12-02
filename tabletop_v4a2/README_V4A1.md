# Restaurant Table v4a.1 — bounded depth-arrival synchronization fix

**Purpose:** Interpret Test 03/04 failure and correct one reproducible software bias
in v4a manual-ROI testing. This is not a production table detector.

## What changed (and what did not)

- The `--depth-wait` option (default **0.09 s**) lets a color image wait briefly for its
  *matching* aligned-depth image. RGB/depth header gap remains **0.015 s**;
  this does **not** authorize a different neighboring frame.
- Added counters `depth_wait_attempts`, `depth_wait_rescues` and `depth_wait_unresolved`.
- Added `select_table_roi.py` to prevent copying example ROI coordinates.
- **No changes** to YOLO model, plane-fitting thresholds, v3 customer model,
  nav or robot movement. Output is diagnostic only.
- The wait occurs in the v4 worker; ROS callbacks spin independently on the main thread.
- 74 local tests pass including 5 new wait-condition checks and a simulated ROS run.
  Real D435/D455 behavior remains to be tested.

## Why your earlier manual ROI failed

You selected `13,215,320,273` but executed the example `200,150,500,350`.
Your image was 640 x 480, and the first ROI is on the left/back of the scene,
not tightly confined to the tall table at the right. The live camera must have
exactly the same framing and resolution as the saved preview.

The prior `manual_roi` log had `paired_rgbd: 38` / `frames_processed: 113`.
When YOLO was skipped, matching was requested before the depth callback arrived;
75 frames therefore showed `DEPTH_TIMESTAMP_MISMATCH`. With YOLO, ~35-40 ms
inference gave the depth frames time to arrive. This software race is the
reason for `--depth-wait`; do not widen the header tolerance to 40 ms.

## Run

```bash
cd ~/Downloads
unzip -o restaurant_table_v4a1.zip
cd ~/Downloads/restaurant_table_v4a1
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
python3 -m unittest discover -s tests -q
```

Keep the RealSense ROS camera running with `align_depth.enable:=true` and
`enable_sync:=true`; no second camera instance. Do not run v3 simultaneously.

### Camera viewpoint is the first constraint

At the very low angle in your screenshots, the top surface of both folding
and tall tables is nearly edge-on. Camera depth cannot perceive the invisible
tabletop through the edge/legs. Position the camera **above the tabletop**, tilt
**approximately 20–35° downward**, and place the table roughly **1–2 m** away.
These are suggested development test conditions, not official requirements.

Save a new stationary-camera preview:

```bash
python3 restaurant_table_v4.py --ros --seconds 12 --roi 0,65,639,479 \
  --max-rate 3 --depth-wait .09 --out results/preview_setup_01 --view
```

**NOTE:** the preceding ROI covers most of a 640x480 frame as a temporary
*diagnostic preview only* and is *not* a valid tabletop ROI. If RGB isn't
640x480, replace it with full-frame bounds from actual camera messages.
Better: run regular YOLO mode for 12 seconds instead and use its saved preview:

```bash
python3 restaurant_table_v4.py --ros --seconds 12 --model yolo11n.pt \
  --device cpu --out results/preview_yolo_01 --view
```

Without moving the camera, pick the tabletop ROI from one saved preview:

```bash
python3 select_table_roi.py --image results/preview_yolo_01/previews/frame_00000.jpg
```

Use a **real filename from** `ls results/preview_yolo_01/previews/`; the
above name is illustrative. This prints `ROI_PIXEL_COORDS=x1,y1,x2,y2`.
Do **not** use the old sample `200,150,500,350`.

While keeping the camera stationary and table visible, run:

```bash
python3 restaurant_table_v4.py --ros --seconds 25 \
  --roi X1,Y1,X2,Y2 --depth-wait .09 \
  --out results/manual_fixed_01 --view
python3 report_v4.py --dir results/manual_fixed_01
cat results/manual_fixed_01/table_summary.json
```

Replace `X1,...` with actual selected numbers. The folder must be unused.

### Interpret outcome

- `paired_rgbd` should be a high fraction of processed frames; compare
  `depth_wait_rescues` against `depth_wait_unresolved`.
- If pairing is fixed but `INSUFFICIENT_DEPTH_POINTS` persists: the visible top
  is too small, reflective, too far or occluded; reposition first.
- If pairing and depth support are good but `NO_APPROX_HORIZONTAL_PLANE`:
  inspect camera tilt/calibration and fitting assumptions.
- If YOLO misses the table but a **correct** manual tabletop ROI succeeds:
  it is a 2D detection/cropping problem.
- Even if a green plane appears, it is **not verified as a tabletop**;
  the fitted plane may be the floor. Do not send XYZ to navigation or arms.

No navigation, manipulation, TF, 3D table ID or guaranteed collision-free area.

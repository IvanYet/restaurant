# v7A.4.6 — REBASED to a moved D455 camera

**This is the complete original v7A.4.6 project plus a new-view rebuild helper.**
The perception and clearance logic are unchanged. It is a fixed-camera research
validation system, NOT a semantic tabletop/object detector and NOT arm-ready.

## Your fresh recordings (already created on Ubuntu)

This workflow expects the following files to exist in this SAME folder:

- `config/floor_v7a46_new.json` — **new** floor calibration
- `config/empty_table_v7a46_new.png` — new empty RGB reference
- `config/empty_table_v7a46_new.json` — matching metadata
- `results/v7a46_new_empty_baseline/diagnostics.jsonl`
- `results/v7a46_new_empty_baseline/debug_depth/depth_*.npz` (at least 5; your run requested 10)

Do NOT replace them with the bundled `_05` files. The new-view launcher uses only
these fresh paths. Extract with `unzip -o ...` into your existing folder to keep
all new files you already created. Before running anything, verify the D455 is fixed
and the new reference PNG shows the physically empty table.

## Use commands in this order

### A — Test and preview anchor (no D455 driver required)

```bash
cd ~/Downloads/restaurant_tabletop_v7a46
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
bash run_v7a46_newview.sh tests
bash run_v7a46_newview.sh preview-anchor
xdg-open results/v7a46_new_anchor_selection_preview.png
```

**OPERATOR CHECK:** The GREEN rectangle must correspond to the actual serving
tabletop, not a yellow background shelf. The YELLOW proposed anchor cross must
be on the table. If it is not, **STOP**; do not run `make-anchor` or the bottle
tests. Share the preview and baseline debug ZIP to choose the table manually.

### B — New table anchor (offline, saved raw depth)

```bash
bash run_v7a46_newview.sh make-anchor
```

Creates `config/operator_table_anchor_v7a46_new.json`. Requires 5 or more
consistent empty depth samples. Refuses to overwrite an existing anchor.

### C — Fresh anchored empty baseline (live D455)

Terminal 1, if driver not already running:

```bash
source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true enable_sync:=true
```

Terminal 2 (table fully empty):

```bash
cd ~/Downloads/restaurant_tabletop_v7a46
bash run_v7a46_newview.sh make-bootstrap
bash run_v7a46_newview.sh anchor-baseline
```

You should see tabletop `FREE_PATCH_CANDIDATE_UNVERIFIED`,
`surface_anchor_status=MATCHED` in the saved diagnostics, and stable candidate
frames. This run creates `results/v7a46_new_anchored_baseline/`. If matching
fails, DO NOT continue. The command refuses to overwrite previous runs.

### D — Derive and validate two new target points (offline)

```bash
bash run_v7a46_newview.sh make-main-probe
xdg-open results/v7a46_new_original_target_preview.png
bash run_v7a46_newview.sh choose-alternate
xdg-open results/v7a46_new_alternate_target_preview.png
```

The helper will choose a 3D point only if it is temporally tight (at least
8 stable frames in an empty baseline segment) and accepted on at least 90%
of the **new raw empty** samples. It searches a short set of alternate pixels,
requires at least 9.5 cm between target points, and independently checks the
alternate point on at least 90% of the new empty raw samples. If none qualifies,
it **fails**: change the camera/table view and recalibrate, or send the preview
and debug data for a new selection strategy. Do not force the old (265,210).

The preview shows first point CYAN, second point ORANGE. During the LIVE tests,
the second (active) point is shown as CYAN. Its location is camera-relative and
must be visually confirmed before placing bottles.

### E — Four live validation cases

Keep D455 and table stationary. Run one at a time in Terminal 2:

```bash
bash run_v7a46_newview.sh empty
bash run_v7a46_newview.sh opaque-on-point
bash run_v7a46_newview.sh transparent-on-point
bash run_v7a46_newview.sh restored
```

- Empty: the NEW cyan target should be eligible.
- Opaque: place the **base** of a non-transparent bottle directly on the NEW cyan marker; hands out before recording.
- Transparent: substitute transparent bottle at the SAME marker; hands out.
- Restored: fully remove bottle AND hand before recording starts.

### F — Report and upload

```bash
bash run_v7a46_newview.sh report
bash run_v7a46_newview.sh pack
```

Upload `~/Downloads/v7a46_newview_second_point_debug.zip`. The ZIP contains the
fresh calibration and RGB image; inspect them for privacy before uploading.

## Acceptance criteria and limitations

At least 90% RGB/depth matched intervals; at least 90% point-evaluation coverage;
new target accepted in empty/restored and rejected when occupied in at least
90% of evaluated frames. Any rejection from lost support is conservative, not
proof that a transparent object has been recognized. The vision-only point is
NOT physical arm-safe: independent robot TF extrinsic calibration, object/hand
clearance, grasp/release strategy, reachable workspace, and collision testing
are still required.

**Safety guard:** Old `_05` calibration and probe files remain in the folder
for archived experiments, but this new runner does not use them. No old pixel
coordinates are hardcoded into new-view detection.


## Fix for the anchor-baseline `--target-probe` requirement

Earlier new-view ZIPs had a circular dependency: the anchored v7A.4.4
baseline required `--target-probe`, but the final main probe was scheduled
to be generated from that anchored baseline. This corrected ZIP adds
`make-bootstrap` to generate an **interim** probe from the new floor/RGB
calibration, new operator anchor and current-view saved empty-depth samples.
It will only write the interim probe if at least 90% of eight or more saved
real empty-table samples accept it. `anchor-baseline` then uses this interim
probe; `make-main-probe` still derives the final probe from the anchored live
run and checks it independently.

**Resume after successful make-anchor:**

```bash
bash run_v7a46_newview.sh make-bootstrap
bash run_v7a46_newview.sh anchor-baseline
bash run_v7a46_newview.sh make-main-probe
bash run_v7a46_newview.sh choose-alternate
```

Never reuse the old `_05` target coordinates for the moved camera. All
outputs remain camera-frame, diagnostic-only, and not arm safe.

### Version-note: Nov 8 — repaired `anchor-baseline` prerequisite

The first rebase ZIP accidentally ran the v7A.4.4 detector without its
mandatory `--target-probe`. The patched launcher now expects an **audited
bootstrap probe** and stops before ROS startup if it is absent. Run
`bash run_v7a46_newview.sh make-bootstrap` once after `make-anchor`. It uses
only the new-view baseline and retains the >=90% empty-scene probe gate.
The bootstrap is used exclusively for an anchored empty baseline; the final
main and second probes are still created and validated separately.

Your files `config/floor_v7a46_new.json`, `config/empty_table_v7a46_new.*`,
`config/operator_table_anchor_v7a46_new.json`, and the new empty baseline
are *not* included in this ZIP; extracting over the existing project folder
preserves them. Never delete or reset the existing folder before extracting.

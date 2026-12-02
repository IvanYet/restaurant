# Restaurant Vision v7A.4.4 — Occlusion-tolerant anchored tabletop + probe RGB sensitivity audit

**Purpose:** Address the specific failure observed in your `v7a43_on_point_challenge_debug.zip`, while keeping D455 perception **read-only**. No robot motion, table semantics, object identity, navigation, TF, arm reachability or collision clearance is implemented.

## Precisely what was observed in v7A.4.3

The four runs each processed 34 paired RGB/depth intervals from 35 attempts. The baseline probe was eligible on **34/34** empty and **34/34** restored frames. With an opaque bottle, it was explicitly rejected in **4/4 evaluated** frames, but **30/34** frames had no placement candidate; with a transparent bottle, it was rejected in **6/6 evaluated** frames, with **28/34** frames withholding a placement candidate. **Most bottle frames could not evaluate the probe because the selected tabletop failed the anchor match**. Do not misreport 30/34 or 28/34 as verified bottle-footprint clearance.

In rejected tabletop-candidate frames, the tabletop's observed image rectangle and plane normal remained nearly unchanged, while its RANSAC representative point moved laterally by approximately 20–28 cm. The original anchor used a strict 18 cm *3D point-to-point* threshold and rejected that very same tabletop. The backdrop shelf had a very different image bounding box and remained an obviously separate surface.

The transparent bottle generated **zero standard 28-level RGB changed pixels** inside the 30-pixel-radius cyan probe in the original recording, even though it was visible in RGB. Raw matched RGB frames saved in the ZIP show that a *weaker 20-level difference* exists, but a weak change is not verified object segmentation and should not be silently treated as collision safety.

## Changes in v7A.4.4

1. **Occlusion-tolerant anchoring** in `surface_anchor_v7a42.py`: the original center-distance rule remains. An alternative match is permitted only when the plane and operator-selected support region agree simultaneously: substantial image bounding-box IoU (>=0.84), tabletop height within 3 cm, normal within 8 degrees, saved anchor point within 3 cm of the detected plane, and the original operator-selected pixel inside the observed support bounding box. This specifically tolerates a shifting *representative plane point*, while continuing to reject the background shelf. It does **not** prove semantic table identity or handle moving cameras.
2. **Local RGB sensitivity diagnostics** in `rgb_probe_v7a44.py`: compare raw synchronized RGB vs saved empty-table image at pixel-difference thresholds 20 and 28 within a 30-pixel radius around the cyan marker. Recorded as `probe_rgb_sensitivity_audit` in every frame. The normal RGB obstacle detector stays at **28** by default; the weaker 20 threshold is **diagnostics only** and never authorizes or vetoes a candidate.
3. **Transparent report interpretation** in `inspect_probe_v7a44.py`: separate RGB-depth pairing, anchor coverage, explicit baseline-point evaluation, current-frame eligibility, and standard vs weak RGB change evidence. Report `INCONCLUSIVE` if the probe is not evaluated in enough frames. Provisional results are not manipulation safety.
4. **Offline reproducibility** in `replay_v7a44_on_point.py`: replays all saved raw RGB+depth samples. The ZIP contains the precise 40-sample evaluation results. The complete 34-frame RGB recordings were not saved, so these results cannot replace a new 35-second live test.
5. **ROS Humble launcher compatibility**: `run_v7a44.sh` does not use Bash `set -u`.

## Local verification, no camera required

Unzip to `~/Downloads/` and execute:

```bash
cd ~/Downloads
unzip -o restaurant_tabletop_v7a44.zip
cd restaurant_tabletop_v7a44
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
bash run_v7a44.sh tests
bash run_v7a44.sh preview
xdg-open results/v7a44_probe_preview.png
```

The package has the `_05` calibration, RGB baseline, table anchor and probe from your previous experiment. **Only reuse them if the D455, tabletop and lighting have remained in the same physical configuration.** Compare the preview with your actual camera viewpoint. The correct target is **cyan pixel (218,212)**, not the yellow provisional point.

If `~/Downloads/restaurant_tabletop_v7a43/results` still contains your previous four runs, run:

```bash
bash run_v7a44.sh replay
```

If the previous results are somewhere else:

```bash
export V7A44_PREVIOUS_RESULTS=/absolute/path/to/results
bash run_v7a44.sh replay
```

This replays 10 saved raw RGB+depth frames per scenario and writes `results/v7a44_previous_40frame_replay.json`.

## Physical test — four 35-second runs

**Terminal 1: RealSense D455 driver** (skip if already running; avoid launching twice):

```bash
source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py \
  align_depth.enable:=true enable_sync:=true
```

**Terminal 2: vision tests**:

```bash
cd ~/Downloads/restaurant_tabletop_v7a44
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate

# A: completely empty tabletop
bash run_v7a44.sh empty

# B: opaque bottle BASE exactly covering cyan marker; remove hand from view
bash run_v7a44.sh opaque-on-point

# C: transparent bottle BASE covering the same cyan marker
bash run_v7a44.sh transparent-on-point

# D: remove bottle and leave entire tabletop empty
bash run_v7a44.sh restored

# Generate one report and package all diagnostics
bash run_v7a44.sh report
bash run_v7a44.sh pack
```

Upload `~/Downloads/v7a44_on_point_debug.zip` (check stored camera images for private content). It includes all four runs, synchronised RGB/depth samples, overlays and the combined report.

**Success criteria, not arm certification:** at least 90% paired processing intervals; probe evaluated on at least 90% of paired intervals in each run; original point eligible on at least 90% of empty/restored evaluated frames; original point rejected on at least 90% of opaque/transparent evaluated frames. In the latter, the lower RGB threshold should demonstrate additional near-probe evidence for translucent material, but a weak RGB change alone cannot establish an occupied object. The plane anchor must continue to reject the background yellow rectangle. If candidate count drops to zero, determine whether that comes from *clearance* or from *missing matched tabletop*; do not conflate them.

## What comes after v7A.4.4

If the probe is evaluated reliably in the complete 35-second live tests, the next step is to test **multiple object positions**, object sizes and viewpoint/lighting changes; independently verify footprint coverage and rejection when no large enough patch remains. Only then begin a separate ROS TF camera-to-robot-frame calibration and arm workspace analysis. Never issue arm goals from these provisional coordinates.

## References and safety

- `config/floor_v7a41_02.json`, `config/empty_table_rgb_v7a41_05.png` and `.json`, `config/operator_table_anchor_05.json`, `config/target_probe_v7a43_05.json` are specific to your **stationary** D455 session.
- No YOLO, no semantic class, no visual SLAM or navigation integration in this package.
- A translucent or transparent object may remain partly unobservable even with RGB differences, and a low pixel threshold can trigger on lighting changes. A different empty-table appearance requires new references.
- Always check that `placement_ready=false`, `arm_safe=false`, `navigation_ready=false`. These are diagnostics, not end-effector commands.

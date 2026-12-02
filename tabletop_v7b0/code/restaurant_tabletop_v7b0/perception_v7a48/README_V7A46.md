# RoboCup Restaurant tabletop vision v7A.4.6 — second-location stress test

This **complete standalone package** contains the prior v7A.4.5 code and a NEW, narrowly scoped validation harness. The working v7A.4.4 perception core is **unchanged**. It does **not** detect object identity or issue arm/navigation commands.

## Prior v7A.4.5 results

- Opaque bottle away from cyan: 34/35 matched processing frames; original probe **34/34 eligible**; 31/34 stable candidates, 0 jumps >5cm.
- Transparent bottle away: 32/35 matched processing frames; original probe **32/32 eligible**; 21/32 stable candidates, **3 jumps >5cm**.
- Secondary/background surfaces correctly rejected 20 and 22 times, respectively.
- In the earlier v7A.4.4 on-point challenge, original probe was rejected **33/33** when covered by opaque and **34/34** when covered by transparent object; those were conservative support/clearance outcomes, *not* verified transparent-object classification.

## Why only one new location?

Offline examination of 10 previously saved empty-table synchronized RGB/depth samples found the eligibility region to be narrow in the current view. Instead of blindly choosing a right-side probe that is not reliably clear, a second camera-frame point at **pixel (265,210)** was selected **about 10.1 cm from the original (218,212)**. It passed **10/10 empty-table replay samples**. This is a camera-frame geometric result, not proof of physical clearance or arm reach. The new point is still relatively near the first: the current visible usable area should be improved and tested from another view before real serving.

The included `reference_samples/empty_table_05/` holds exactly those 10 saved depth+RGB NPZ samples for reproducibility, and `results/v7a46_preliminary_grid_10frames.json` stores exploratory pixel-grid checks. This reference is valid **only if camera, table, lighting, and calibration have not changed**. The new point retains the original calibration hashes; stale files cause refusal.

## Install

```bash
cd ~/Downloads
unzip -o restaurant_tabletop_v7a46_second_point.zip
cd restaurant_tabletop_v7a46
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
bash run_v7a46.sh tests
bash run_v7a46.sh check
bash run_v7a46.sh preview
xdg-open results/v7a46_alternate_target_preview.png
```

The preview uses **orange** for NEW point and cyan for OLD. **During the ROS live run, the NEW point will be drawn in cyan**, because it is the active target. The yellow cross is the *current algorithm-chosen free candidate*, not the target. **Place the bottle's base over the NEW cyan target**, using the preview to identify it. Do not place the bottle on the yellow cross unless the positions happen to coincide.

## Live experiment (camera fixed throughout)

Terminal 1 (if not running):

```bash
source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true enable_sync:=true
```

Terminal 2:

```bash
cd ~/Downloads/restaurant_tabletop_v7a46
bash run_v7a46.sh empty
bash run_v7a46.sh opaque-on-point
bash run_v7a46.sh transparent-on-point
bash run_v7a46.sh restored
bash run_v7a46.sh report
bash run_v7a46.sh pack
```

Each live run lasts 35 seconds and saves up to 10 raw paired frames. Use **only one object** per occupied run; remove your hand BEFORE starting each recording. Capture a truly settled restored scene. Verify the NEW point starts eligible during empty baseline. The experiment is invalid if the D455 or the table moved relative to the `_05` floor/RGB/table anchor.

The report provides full-run and settled rates. We want at least 90% synchronized intervals and ≥90% probe evaluation coverage; empty/restored should accept the target ≥90%, each occupied test should reject it ≥90%, **assuming the object's base physically covers the marked point**. Rejection due to insufficient observed support is conservative but not transparent-object recognition.

Creates `~/Downloads/v7a46_second_point_debug.zip`; upload for review. Inspect imagery for privacy before sharing.

## Engineering follow-up

If both occupied tests and settled restoration succeed at this second location, widen testing to new, better-observed tabletop regions and object footprints. If eligible points are concentrated in a 10 cm strip, improve the camera view/table environment and recalibrate. Only afterward start timestamped camera-to-robot transform validation, reachability, collision checking and physical arm-placement testing. No part of this package commands the robot.

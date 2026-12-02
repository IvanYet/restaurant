# RESTAURANT VISION - FINAL HANDOFF (8 NOV 2026)

**What this is:** A verified archive of the experimental Restaurant Task computer-vision work, with a read-only fixed-camera tabletop detector and a separate customer-wave detection reference pipeline. It is **NOT** a single end-to-end Restaurant Task robot application. It does **NOT** place objects, navigate, identify people persistently, or transform camera observations into a robot base frame.

## Contents
- `code/restaurant_tabletop_v7b0/`: v7B.0 offline integration export and unchanged tested v7A.4.8 perception sources. All required new-view calibration snapshots are inside `perception_v7a48/config/`.
- `reference_modules/`: previous independently developed customer-waving, evidence, sessions, depth quality, and camera-relative seating-zone ZIPs. These modules are **not** integrated with the v7A tabletop runner. They require their own README instructions and, for pose inference, the separate YOLO11n-Pose weights.
- `data/`: three uploaded and verified handoff outputs (136-row CSV + two JSON audits).
- `evidence/`: original diagnostic screenshots from waving and v7A.4.8 tabletop tests, plus coverage/target figures.
- `docs/Restaurant_Vision_Command_Guide.docx`: setup, exact commands and troubleshooting.
- `docs/Restaurant_Vision_Roadmap_Report.pdf`: 7-page teammate-facing illustrated timeline with dedicated full-size original test image galleries on pages 5-7 and validated results.
- `bin/restaurant_vision.sh`: convenience shell entrypoint; no ROS required for tests/audit/export.

## 30-second offline sanity check
```bash
cd ~/Downloads
unzip -q Restaurant_Vision_Final_Handoff_2026-11-08.zip
cd Restaurant_Vision_Final_Handoff_2026-11-08
bash bin/restaurant_vision.sh verify
bash bin/restaurant_vision.sh tests
bash bin/restaurant_vision.sh audit
bash bin/restaurant_vision.sh export
```

## Optional live preview (fixed D455 only)
Start D455 ROS 2 Humble in another terminal once:
```bash
source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true enable_sync:=true
```
Then, in package root:
```bash
bash bin/restaurant_vision.sh live general
```
**Only** use the included reference files if the D455 and tabletop have remained exactly where they were during the recorded `v7a46_new` calibration. If camera moved, do not run with stale floor/RGB/anchor/target; recalibrate and rebuild anchor/probe before live use. View is observational; no arm or Nav2 goals.

## Verified v7A.4.8 challenge (35 expected processing intervals each)
| Scenario | Paired | Probe accepted | Probe rejected | Non-evaluable |
|---|---:|---:|---:|---:|
| Empty | 34/35 | 33/34 | 1/34 | 0 |
| Opaque covering target | 34/35 | 0/33 | 33/33 | 1 |
| Transparent covering target | 34/35 | 0/34 | 34/34 | 0 |
| Restored empty | 34/35 | 34/34 | 0/34 | 0 |

The transparent-object result was achieved primarily by conservative lost-support geometry, **not** by reliably recognizing a transparent bottle. No measured camera-to-robot extrinsics; robot-space target values are blank.

## Next robot integration dependencies
1. Confirm final D455/Orbbec mount and base/arm/optical frame names.
2. Collect URDF/TF tree and actual timestamped robot state.
3. Measure and independently verify camera-to-base extrinsics; recalibrate after remounting.
4. Establish full table extents, object footprint and reachability/collision limits.
5. Only after physical safety and planning validation, connect to the navigation/manipulation stack.

## Reproducibility
`bin/verify_handoff.py` compares the two audits, camera-frame exports, and SHA256 fingerprints of 4 calibration files. Source has 9 v7B.0 integration tests + 189 perception tests + 10 third-point test cases, executed successfully in the handoff environment. Unit tests do **not** substitute for live hardware validation.

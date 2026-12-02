# Restaurant v3.1 — read-only pose quality diagnostics for two-person waving

**Purpose:** Determine why some participants enter `POSE_UNCERTAIN` for tens of observations, without changing the working v3 + v5 customer evidence behavior.

**Source basis:** Exact v3 source, with only a read-only log addition to `restaurant_signal_node.py` and a new pure diagnostic module. `wave_logic_v2.py`, `restaurant_depth_v3.py`, `depth_localizer_v3.py`, `customer_calls_v2.py` remain unchanged.

**Important logic detail:** The v3 display initially calls the pose `POSE_UNCERTAIN` when either wrist, either shoulder, or shoulder span is not valid. *But if at least one raised side is valid*, it displays `RAISING`, `HAND_RAISED` or `WAVE_CONFIRMED`. Therefore a `POSE_UNCERTAIN` frame has no currently valid raised hand (and at least one low-quality keypoint); the *reason* and the person's actual attempt cannot be inferred from state totals alone. A hand can be eligible despite the other wrist being low-confidence, and this new log captures that separately.

The diagnostic records per tracklet at each processed frame: individual left/right shoulder and wrist confidences, shoulder pixel width, which side is valid and raised, accumulated wave-history samples, relative amplitude/reversal counts, and visibility issues. No person identity, ROI selection, model change, Nav2 interface, or table classification.

## Install and test

Download `restaurant_pose_diagnostics_v31.zip` to `~/Downloads`, then:

```bash
cd ~/Downloads
unzip -o restaurant_pose_diagnostics_v31.zip
cd ~/Downloads/restaurant_pose_diagnostics_v31
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
python3 -m unittest discover -s tests -q
```

## Run D455, with v5 evidence unchanged

Start your existing D455 aligned depth ROS launch in a separate terminal, only once. Then run **this** diagnostic variant of the v3 node, NOT the original v3 simultaneously:

```bash
cd ~/Downloads/restaurant_pose_diagnostics_v31
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
python3 restaurant_depth_v3.py \
  --ros --seconds 75 \
  --model ~/Downloads/restaurant_vision_v0/yolo11n-pose.pt \
  --device cpu --stationary-camera --view \
  --out results/two_people_diag_01
```

Person A and B approximately 1.5–2.5 m from camera, both wrists and shoulders visible; stand side-by-side with no overlap. Have only B wave horizontally for 2 seconds while A stays still; then reverse. Keep hands visible.

**Optional v5**: You can also run `restaurant_customer_v5.py` from its original folder before starting this variant, using `--snapshot-root ~/Downloads/restaurant_pose_diagnostics_v31/results` and its own new output directory. ROS topics and event JSON remain unchanged; v5 evidence still works.

## Analyze

```bash
cd ~/Downloads/restaurant_pose_diagnostics_v31
python3 report_pose_v31.py --dir results/two_people_diag_01
cat results/two_people_diag_01/summary.json
```

The new file `results/two_people_diag_01/pose_quality_v31.jsonl` is logged in addition to all original v3 outputs. The report shows per-track quality issues and maximum wave progress. **Maxima are from possibly different moments**, and a tracklet does not prove a persistent physical identity. A long `POSE_UNCERTAIN` run while a person is not waving does not itself imply a detection bug.

**No optimization changes in this build.** It explicitly prioritizes getting a reliable diagnosis before changing sensitivity, tracking associations, or models.

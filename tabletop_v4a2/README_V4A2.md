# Restaurant Table Vision v4a.2 — Same-frame live ROI selection

## Why this version exists

Previous v4a.1 asked you to select a rectangle from a **saved preview JPEG**, then
reuse its coordinates during a **later live camera session**. That is not a valid
controlled geometry test if camera pose/framing/resolution has changed. An overlay
preview also has a text banner, and its image viewer may render the screenshot
at a different on-screen size. The important coordinates are original image
pixels, not viewer window pixels. In the earlier test you selected
`13,215,320,273` but used example `200,150,500,350`; those are not the same
ROI.

v4a.2 adds `--select-roi-live` to the existing v4a.1 code. It **does not**
change YOLO, v3, or RANSAC plane-fitting thresholds. The 90-ms bounded depth
arrival wait and 15-ms timestamp tolerance are unchanged.

## Run from the existing Ubuntu environment

```bash
cd ~/Downloads
unzip -o restaurant_table_v4a2.zip
cd ~/Downloads/restaurant_table_v4a2
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
python3 -m unittest discover -s tests -q
```

Keep your existing RealSense ROS camera running, with aligned depth enabled.
Do not start another camera process or run vision v3 concurrently on the CPU-only laptop.

Use a **stationary camera** with a table's top surface actually visible (put
camera above tabletop height and tilt slightly down). Prefer around 1–2 metres
for the first audit. Then execute:

```bash
python3 restaurant_table_v4.py \
  --ros \
  --select-roi-live \
  --view \
  --seconds 30 \
  --out results/live_selected_01
```

In the OpenCV live preview:

1. Look at the *live* view of the table; settle the camera and **do not move it afterwards**.
2. Press **S** to freeze the currently displayed RGB frame.
3. Select only the visible tabletop using the mouse; avoid legs, floor, chairs
   and the black status banner. Press **ENTER** to confirm. Press **C** to cancel.
4. The software validates the selected original-image rectangle, saves its
   exact pixel coordinates and image resolution, and starts the 30-second
   depth test **after** selection.
5. The live overlay should outline exactly the selected position, provided
   the camera has stayed still. Press **Q** to stop early.

Useful output:

```bash
cat results/live_selected_01/selected_roi.json
cat results/live_selected_01/table_summary.json
python3 report_v4.py --dir results/live_selected_01
xdg-open results/live_selected_01/selected_roi_visual_check.jpg
```

The software rejects changed RGB resolution and refuses out-of-bounds,
status-banner or too-small selection. It does **not** detect physical camera
motion; therefore manually selected ROI does not follow a moved table or
moving robot. To test moving cameras, use object tracking or camera-to-world
geometry in a later module.

## Interpretation

- Many `paired_rgbd` observations but `INSUFFICIENT_HORIZONTAL_SUPPORT`:
  depth is available but the plane-fitting hypothesis is failing, or the
  selected region does not represent a physical horizontal surface.
- `INSUFFICIENT_DEPTH_POINTS` despite matched frames: surface/lighting,
  range/angle, or ROI size may affect depth sampling.
- `DEPTH_TIMESTAMP_MISMATCH` remaining: investigate ROS topic timing and the
  synchronization cache, do **not** loosen the timestamp tolerance blindly.
- `horizontal_plane_hypotheses` may include floor; the result is never a
  verified table or navigation/placement target.

## Safety and scope

Read-only ROS subscriptions. Diagnostic `std_msgs/msg/String` output only.
**No navigation goals, no manipulation commands, no map coordinates.**
Test suite: 79 automated tests, including a simulated ROS + live-ROI UI test.
These simulations do not prove real-world table recognition or depth accuracy.

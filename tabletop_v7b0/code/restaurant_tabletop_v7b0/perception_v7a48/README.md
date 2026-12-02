# v7A.4.8 — Robust third-placement-point validation

**Start with [README_V7A48.md](README_V7A48.md)**. This is the current version.

The remaining bundled documents describe earlier validated stages and are included for reference only. The tabletop detector and clearance rules have not changed in v7A.4.8.

---

# Restaurant tabletop vision — v7A.4.7 sampled workspace audit

**Start with [README_V7A47.md](README_V7A47.md).**

This archive is the next **offline validation package**, based on the real
v7A.4.6 new-camera-view recordings and calibration. The perception algorithm
has not been changed. It contains a coarse 21-point empty-table sample-grid
audit and a proposed third point (if verified by saved depth/RGB replay).

```bash
source /opt/ros/humble/setup.bash
source ~/venvs/restaurant-vision/bin/activate
bash run_v7a47.sh tests
bash run_v7a47.sh audit
bash run_v7a47.sh report
xdg-open results/v7a47_workspace_sample_grid.png
```

The D455 ROS driver is **not needed** to run the offline audit. All outputs are
camera-frame only; **no arm or navigation commands**. The user must visually
inspect the proposed point and may reject it even if offline replay passes.

Historical source and guides remain in `README_V7A46.md` and older files.

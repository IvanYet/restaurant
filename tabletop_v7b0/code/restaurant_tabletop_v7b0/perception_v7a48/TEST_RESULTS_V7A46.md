# v7A.4.6 verification — 2026-11-08

- 187 automated tests passed (182 inherited + 5 new).
- Bash launcher syntax checked.
- Original tabletop placement core unchanged from v7A.4.4; no robot commands.
- New alternate reference pixel (265,210) was derived by intersecting the calibrated anchor plane and the original D455 camera ray.
- Offline replay with 10 saved empty-table paired RGB/depth frames: **10/10 eligible**, with anchor match and unchanged depth/RGB guard settings.
- A grid of 60 exploratory points on the current empty-table view showed a narrow eligible region. The alternate point is approximately 10.2 cm from the original camera-frame point and is not a demonstration of broad workspace coverage.
- No new live D455 recordings or arm placements were performed for this version; occupied-point tests are pending.
- Opaque and transparent bottle detection remain conditional on observed support and RGB/depth evidence; semantic object recognition is unverified.

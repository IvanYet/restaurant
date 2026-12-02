# v7A.4.8 supplied-data evaluation

Source: user-provided `v7a48_robust_third_debug.zip`, four runs; each nominally 35 one-second processing intervals.

| Scenario | Pairs | Probe evaluated | Accepted | Rejected | Evaluation coverage |
|---|---:|---:|---:|---:|---:|
| Empty | 34/35 | 34/34 | 33 | 1 | 100% |
| Opaque on cyan | 34/35 | 33/34 | 0 | 33 | 97.1% |
| Transparent on cyan | 34/35 | 34/34 | 0 | 34 | 100% |
| Restored empty | 34/35 | 34/34 | 34 | 0 | 100% |

The opaque run had **one paired frame without an evaluable support surface**; it must not be counted as geometric obstacle-classification success.
The first empty run had **one geometric clearance rejection** and is not a perfect 34/34 pass.
The saved middle overlays show the bottle bases over the cyan marker.
The RGB change evidence around transparent bottle is not independently validated semantic object detection.

All four meet the provisional >=90% evaluation and acceptance/rejection criteria.
No robot-frame extrinsics or independent physical placement validation is available.

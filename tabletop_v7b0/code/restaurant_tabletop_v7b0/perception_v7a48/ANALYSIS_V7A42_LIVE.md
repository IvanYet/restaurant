# Recorded D455 v7A.4.2 Evaluation — November 8, 2026

Evidence: `v7a42_live_test_debug.zip`, including all three summaries, three 35-row diagnostic logs, seven overlay images and 10 synchronized raw RGB/depth frames per condition. Not a robot-manipulation trial.

| Per-run metric | Empty | Opaque bottle | Transparent bottle |
|---|---:|---:|---:|
| Processed paired RGB-depth intervals | 34/35 | 34/35 | 34/35 |
| Operator-anchored tabletop matched | 34/34 | 34/34 | 34/34 |
| Frames with tabletop RGB-change obstacle cells | 0/34 | 34/34 | 34/34 |
| Median tabletop RGB obstacle cells | 0 | 70 | 33 |
| Median depth obstacle cells | 0 | 6 | 5 |
| Median visible free-region area, m² | 0.0492 | 0.0220 | 0.0324 |
| Stable provisional candidate frames | 31/34 | 30/34 | 31/34 |
| Candidate jumps >5cm | 0 | 1 | 0 |
| Background candidates explicitly rejected | 28 | 10 | 19 |
| Median table height, m above calibrated floor | 0.7614 | 0.7621 | 0.7621 |

**Validated within fixed-camera setup:** matched RGB-depth frames, continuous table anchoring, changed RGB evidence around both bottle conditions, rejection of multiple background plane candidates, reasonable candidate persistence.

**Not validated:** point intentionally occluded by an object; exact occupancy/clearance for transparent materials; semantic table identity; camera relocation; optical calibration independent of floor reference; robot TF/base/map frames; reachability/collision/swept volume; serving safety.

**Next targeted test:** place the object exactly over the **cyan baseline reference point** generated from the stable empty-table run; verify current-frame eligibility of the old point is removed, and its candidate either relocates with clearance or is rejected. Previous bottle placement at table center was not a proof of this failure case.

## Offline development regression

On 30 saved RGB+depth samples (10 each scenario), v7A.4.3 retained v7A.4.2's **same statuses and identical candidate XYZ** (zero numerical distance) with its audit-only probe enabled. The probe point passed 10/10 saved empty frames. In the prior center-bottle samples it passed 6/10 opaque and 8/10 transparent frames. This illustrates that clearance changes even without a bottle deliberately placed on the probe; it must not be taken as evidence of an on-point obstruction pass/fail.

This is a vision-only research test. Provisional targets must not be fed directly to a manipulator or navigation planner.

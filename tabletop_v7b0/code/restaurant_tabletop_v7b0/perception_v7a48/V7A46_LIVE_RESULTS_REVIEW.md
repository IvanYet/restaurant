# v7A.4.6 new-view, second-point challenge — inspected results

**Source:** `v7a46_newview_second_point_debug.zip`, recorded Nov 8, 2026.

Tabletop anchor: operator-selected pixel `(213, 216)`, fitted support height
`~0.758 m`. Main target `(224, 214)`; second tested target `(269, 214)`.

| Metric | Empty | Opaque at second target | Transparent at second target | Restored |
|---|---:|---:|---:|---:|
| Paired processing intervals | 34/35 | 34/35 | 34/35 | 34/35 |
| Probe evaluated | 34/34 | 34/34 | 34/34 | 34/34 |
| Probe accepted | 34/34 | 0/34 | 0/34 | 34/34 |
| Probe rejected | 0/34 | 34/34 | 34/34 | 0/34 |
| No anchor match | 0 | 0 | 0 | 0 |
| Alternate provisional free-patch issued | 34/34 | 30/34 | 21/34 | 34/34 |
| Stable candidate frames | 31/34 | 20/34 | 11/34 | 31/34 |
| Candidate jumps >5 cm | 0 | 3 | 3 | 0 |

Opaque rejection: 16 clearance failures + 18 support failures. Transparent:
20 clearance failures + 14 support failures. These are conservative geometric
outcomes, **not independent transparent-object recognition**. A separate free
patch candidate may still exist while the tested point is occupied. The
camera remained fixed during these recordings. The annotated images show the
bottle over the new cyan point, but physical scale and arm collision checks
remain unverified.

The selected third point in v7A.4.7 is from saved **empty** frames only. It has
not undergone a bottle-on-point challenge; do not treat it as arm-ready.

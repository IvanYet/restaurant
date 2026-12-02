# Uploaded v7A.4.7 results review

| Scenario | Pairs / 35 ticks | Probe evaluated | Probe accepted | Probe rejected |
|---|---:|---:|---:|---:|
| Empty | 33 | 33 | 26 | 7 |
| Opaque on third | 34 | 34 | 0 | 34 |
| Transparent on third | 34 | 34 | 0 | 34 |
| Restored | 34 | 34 | 30 | 4 |

Missing matched image pairs: 2, 1, 1, 1 respectively. Tabletop anchor not lost in the evaluated frames. All 7 empty-table and 4 restored-table probe rejections were `PROBE_FAILS_CURRENT_CLEARANCE` (not RGB obstacle detection). In the bottle scenarios, rejection reasons were opaque: 8 clearance + 26 missing observed support; transparent: 34 missing observed support. On-board transparent object recognition is NOT validated.

The failed third target `(348,210)` was ~18.3cm from the nearer of the original two tested points but is marginal in the observed footprint. Alternative `(188,200)` replayed eligible on 10/10 new empty and 10/10 restored raw RGB/depth frames; it is ~14.7cm from the nearer known point. Full live test remains to be completed.

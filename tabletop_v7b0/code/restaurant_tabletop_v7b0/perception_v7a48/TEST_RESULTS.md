# v7A.4.4 regression test results

- Python unit tests: **176 passed**, including 11 new tests for in-plane representative-point shift, background rejection, wrong plane/height/normal/click, and weak RGB change diagnostics.
- Complete original v7A.4.3 four-run audit: 34 paired intervals each; empty/restored probe eligible in 34/34; opaque 4 evaluated/4 rejected with 30 no-candidate frames; transparent 6 evaluated/6 rejected with 28 no-candidate frames. Nearly all non-evaluated bottle frames were due to `NO_SURFACE_MATCHES_OPERATOR_ANCHOR`. This is **inconclusive** for a >90%-coverage point-clearance test, despite conservative withholding.
- Saved real synchronized RGB+depth offline replay: **40 samples, 10 per scenario**, all using unchanged `--rgb-change-threshold 28` and new anchoring. Surface anchor matched **10/10** in every scenario. Probe passed **10/10** empty, was rejected **10/10** opaque, rejected **10/10** transparent, and passed **10/10** after restoration.
- Median raw RGB change pixels inside 30px probe at weak 20-level threshold: empty **43**, opaque **1,409**, transparent **273.5**, restored **39.5**. These are environment-specific diagnostic observations and **not** object-detection or safety classifications. At standard 28-level RGB mask threshold, the transparent bottle generated no near-probe mask evidence, despite being physically visible.
- The original background shelf is still rejected by the overlapping coplanar footprint anchor requirement in unit and saved-frame replay. No proof of general table recognition; the camera was stationary.
- **Live v7A.4.4: NOT YET TESTED.** Full 34-frame object experiments must be repeated to determine whether the change generalizes across all frames.
- Safety: camera-frame only; no arm, map or navigation goals; `placement_ready=false`, `arm_safe=false`.

Offline replay data: `results/v7a44_saved_40frame_replay.json`.

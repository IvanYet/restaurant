# v7A.4.5 validation results

- **182 automated tests passed** (176 inherited v7A.4.4 tests + 6 new report tests).
- Re-evaluated all four user-uploaded 35-interval v7A.4.4 runs using only their recorded diagnostics; archived in `results/v7a45_prior_v7a44_audit.json`.
- Full-run vs settled-window report distinguishes beginning-of-run visual transitions without discarding original results.
- Observed from saved overlay: an operator's hand appears during the first restored frame. This is a plausible cause of the early rejections, not automatic hand classification.
- **Not yet live-tested:** the new `opaque-away` and `transparent-away` validation protocols.
- The underlying detector/obstacle logic is unchanged and still vision-only.

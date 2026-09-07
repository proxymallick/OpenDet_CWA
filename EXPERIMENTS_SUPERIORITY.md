# Practical superiority experiment plan

This plan separates a useful empirical claim from a single-run demonstration.
The frozen specification is `configs/experiments/superiority_matrix.json`.

## What must be demonstrated

1. **Matched performance:** the proposed centered class-specific CWA model must
   improve unknown AP and wilderness impact over the official OpenDet-style
   baseline on the hardest fixed split (`voc_coco_20000_test`), while known AP
   remains non-inferior.
2. **Error-volume robustness:** AOSE must improve after normalization by the
   number of unknown objects, rather than relying on an unnormalized count.
3. **Training-seed reliability:** conclusions use three paired seeds and 95%
   paired t intervals. A single favorable seed is not evidence of superiority.
4. **Mechanism identification:** spectral normalization alone, historical
   broadcast CWA, raw class-specific CWA, centered CWA, and lower-scale CWA
   isolate whether any gain comes from the intended class-dependent geometry.
5. **Operational validity:** every classifier/loss construction must complete a
   four-GPU smoke run, and every claimed full run must pass provenance,
   completeness, numerical-finiteness, checkpoint-structure, anchor, and
   eight-split evaluation checks.

## Frozen primary rule

The primary comparison is `centered_v5` versus `opendet` on
`voc_coco_20000_test`, with all three paired seeds. `SUPERIOR` requires:

- mean AP_U improvement at least 1.0 point and a positive 95% paired interval;
- mean WI reduction at least 1.0 point and a positive 95% paired interval;
- mean normalized-AOSE relative reduction at least 5% and a positive 95%
  paired interval; and
- the lower 95% bound for AP_K change above the -1.0-point non-inferiority
  margin.

Failure of this joint rule is reported as `NOT_ESTABLISHED`; the threshold is
not changed after seeing results.

## Artifact inspection and redo policy

Each output directory contains a timestamp-free manifest keyed by Git commit,
dirty-tree state, matrix/config hashes, seed, and schedule. A run is accepted
only when its resolved config matches that manifest, training reaches iteration
160,000 with finite metrics, the final checkpoint is finite and has the correct
classifier/anchor construction, and all eight evaluation splits contain AP_K,
AP_U, WI, AOSE, unknown count, and AOSE per 1,000 unknown objects. Accepted
artifacts receive hashes in `artifact_validation.json` and are included in the
aggregate automatically.

A valid interrupted run is resumed. A corrupt, incomplete, or fingerprint-
mismatched run stops the queue for diagnosis and may be rerun only after the
cause is recorded; it is never silently overwritten. A statistically weak or
negative result is not grounds for rerunning or omitting a seed. Geometry is
measured after each accepted run so a performance gain can be connected to (or
shown to conflict with) the claimed anchor mechanism.

## Execution and resources

Run `bash tools/vastai/run_superiority.sh smoke` before the full queue, then
`bash tools/vastai/run_superiority.sh matrix`. On the existing four RTX 3060
instance the 18 sequential full runs are expected to take roughly 10--12 days
at the previously observed per-run speed. Checkpoints every 20,000 iterations
make interruptions recoverable and keep the projected artifact volume within
the instance's currently reported free space, subject to continuous disk
monitoring.

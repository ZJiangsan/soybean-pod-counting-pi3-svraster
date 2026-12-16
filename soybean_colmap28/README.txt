Full-view soybean comparison • Trinity
From HOME, run bash soybean_colmap28/submit.sh native
This submits 28 new COLMAP reconstructions (up to five GPUs in parallel).
Use native for the original shared-PINHOLE COLMAP benchmark. It estimates
calibration as well as poses. To isolate extrinsics instead, use fixed in
place of native. Fixed uses the archived Pi3 calibration per frame and
checks it after registration. It is a separate sensitivity experiment.
Each invocation creates a new run. Do not submit both unless desired.

The reference pipeline is the saved full-view guided run W53klail.
The local code checks frames, split membership and masks on Trinity.
Global similarity alignment places COLMAP in a common frame and does
not fit individual camera poses to guided poses. SVRaster runs 20000
iterations with 0.95 bounds and crop. The prior seed cloud supports
component cleanup. Saved 2D predictions are reused. Association, support
at 15 and 20 percent, mask merging, denoising, spatial recovery and strict
pair decisions are applied without consulting the annotation totals.
Only report.py reads references.csv. The rules were developed using these
plants, so this is a paired retrospective comparison.

Results are saved under HOME as soy_col28_MODE_RANDOM.zip. Inspect
summary.txt for completion. If incomplete, return the same zip for diagnosis.
The run directory printed at submission contains logs, models, projections
and strict label arrays under assignments. Incomplete registration is a
failure. No substitutions or reduced-cohort averages are made.
The reported timing covers the new COLMAP camera stage only. Do not use
the half-view speed ratio for these full-view runs. The return zip excludes
models and images. Check available storage for the 28 reconstructions.

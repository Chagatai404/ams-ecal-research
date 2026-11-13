# EXP-020 results: read Amendment A5 first

The decision fields in `exp020_rung2.json` and `exp020_rung3.json` (`q2_structure_detected: true`, `q2_sign: 1`) are **superseded**. They were computed against the 3 mm shell-shuffle surrogate, which flattens the radial gradient inside each ring. A shower with no structure at all already gives most of the measured Delta_2. The files are kept exactly as run.

- **Diagnostic.** `exp020_null_leakage.json` and `exp020_fig_null_leakage.png` (rung `null_leakage` in `src/ams_ecal/multiscale_estimators/em_scaling_surrogate.py`).
- **Reading.** `research/COMPLETED_WORK.md` section 4.8. Q1 (structure beyond the envelope) is not established; Q2 (a scaling law) cannot be tested with 3 mm voxels (`exp020_rung0b_plateau_calibration.json`).
- **Failed control run.** `exp020_rung1_first_attempt_estimated_axis_FAILED_NULL.json` is the null control that failed with an estimated axis (Amendment A3).
- **Not committed.** The per-event record files (`*_records.npz`, about 56 MB) are local only. The code regenerates them.

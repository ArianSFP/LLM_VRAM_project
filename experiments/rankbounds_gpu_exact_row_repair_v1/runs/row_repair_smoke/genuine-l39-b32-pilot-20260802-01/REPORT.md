# Genuine exact-row smoke

This run uses authenticated exact DOWN activations and source Q8 rows. Continuous interval and mixed-vector results are Grade B1; captured backend comparisons are Grade A diagnostics. The native CPU helper independently pins the Q8 sparse-row arithmetic but is not an intended-runtime path.

Containment failures: 0. Continuous false seals: 0. Backend false seals: 0. K=2 continuity is blocked because layer 39 was not reexecuted from the repaired layer-38 vector.

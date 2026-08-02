# Genuine exact-row smoke

This run uses authenticated exact DOWN activations and source Q8 rows. Continuous interval and mixed-vector results are Grade B1; captured backend comparisons are Grade A diagnostics. The native CPU helper independently pins the Q8 sparse-row arithmetic but is not an intended-runtime path.

Gate B passes for the Grade-B1 continuous layer-local smoke: containment failures 0, continuous false seals 0, and every mixed continuous vector exact after fallback. The separate backend fallback diagnostic also passes: captured-word false seals 0 and every mixed backend vector exact, relying on the independently pinned CPU Q8-row audit. This is not deployable Grade C; no GPU directed-bound, signed-refinement, or authoritative sparse-Q8 kernel was executed.

Gate C continuity is blocked because layer-39 `x_down` was loaded from the authenticated trace rather than recomputed by forwarding the merged layer-38 vector. The bit-identical repaired layer-38 hidden vector permits substitution, but substitution is not promoted to an executed two-layer forward claim.

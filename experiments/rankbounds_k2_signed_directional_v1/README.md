# K=2 signed-directional certification experiment

This isolated experiment tests whether the compact signed final-down
certificate scales from layer 39 to the genuine layer-38-to-39 suffix, and
whether signed directional gate/up corrections through SwiGLU materially
improve over independent coordinate boxes.

The source identities are deliberately separate:

- `source_parent_commit` is
  `f957a5f78faa1cf66cfbec487daf4590e0b1956b`.
- `source_experiment_head` is
  `39206f5afaf96474f6edb5bbb7c2bc831c4e88ac`, the completed multilayer
  experiment and immediate read-only source.
- `new_experiment_head` is
  `ae5a9b045c56b1c15688aa7bb64c6414aa2582fa`, the tested implementation
  freeze used by the corrected sealed VJP diagnostic. It is a strict
  two-commit descendant of the source experiment head on
  `agent/rankbounds-k2-signed-directional-v1`.

The authoritative 36,903,140,320-byte model independently verifies as
`d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`.
Its recorded source is `unsloth/Qwen3.6-35B-A3B-GGUF` at revision
`10fcfcad3b0e6a9f34c382b1fe98195762dd1186`.

Current evidence consists of an authenticated replay-input-complete one-token
trace, exact callback-disabled/callback-enabled equivalence, and a continuous
float64 suffix replay diagnostic for eight requested output-head rows. Replay
run `genuine-20260802-07` authenticated all inputs, reverified the model, and
passed 67 gross semantic sentinels. No scale-aware Gate-A threshold was
selected, Gate A remains false, and the run is not a scientific replay result,
Grade-B VJP result, K=2 statistic, or certificate. A subsequent sealed
pre-Gate-A VJP diagnostic produced 12 finite-difference records for candidate
11 versus competitor 1528, but thresholds and scientific use remained
disabled because Gate A and the cache-forward alignment contract have not
passed.

All completed source experiments and declared scientific inputs remained
read-only; the completion isolation comparison passed with zero failures and
zero warnings.
New code, traces, caches, databases, runs, tables, plots, checkpoints, and
temporary files belong below this directory. No artifact is currently
remote-only: the authoritative model and complete trace are present locally,
while persistent mirrors remain on network volume `cywrify8o4` at
`/workspace`.

Evidence is fail-closed and graded exactly as defined in
`EVIDENCE_BOUNDARY.md`. Unavailable values are never replaced with zero.
Held-out data remains closed until a complete operating point is frozen and
independently authorized.

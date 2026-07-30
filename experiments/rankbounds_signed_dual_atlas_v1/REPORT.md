# Signed Dual Atlas Experiment Report

## Outcome

The experiment is scientifically blocked before baseline reproduction because
the hard source-isolation contract failed during the GGUF metadata audit.

The authoritative model itself passed SHA-256 and geometry verification:

- SHA-256:
  `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`
- 40 transformer layers
- 256 routed experts per layer
- 8 selected experts per token
- residual width 2048
- expert intermediate width 512
- 248,320 output rows
- final-layer down shape `[2048, 512]` per expert
- output-head shape `[248320, 2048]`
- no output-head bias tensor
- positive RMSNorm epsilon

These are input-audit facts, not experimental certificates.

## Blocking incident

The trace-source before snapshot was generated at
`2026-07-30T22:12:24.9826122Z`. At `2026-07-30T22:13:43Z`, an audit process
imported `rankbounds_nvme.gguf` without `python -B` or
`PYTHONDONTWRITEBYTECODE=1`, creating three `.pyc` files inside
`TRACE_SOURCE_DIR`. The task explicitly says not to modify or delete any source
file and that an unexpected source-tree change is blocking. The files were
therefore preserved in place and the experiment stopped.

See `provenance/isolation_failure.json` for a complete reproduction record.

## Evidence and verdicts

- Continuous head folding: **BLOCKED** (graph preconditions inspected; required
  controlled and genuine-trace arithmetic tests not run)
- Signed dual representation: **BLOCKED**
- Activation codebook: **BLOCKED**
- Proof atlas: **BLOCKED**
- Vocabulary tree: **BLOCKED**
- Authoritative dynamic-Q8: **BLOCKED**
- Primary verdict: **SCIENTIFICALLY BLOCKED**

No certificate, validation rate, storage projection, or performance claim is
made.

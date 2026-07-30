# Design Decisions

This file records the contracts used by the isolated NVMe sealing experiment.
An accepted software contract is not, by itself, a scientific result.
Decisions marked provisional require additional evidence before stronger
claims are allowed.

## DD-001: isolation and authoritative model

Status: accepted.

The only scientific weight source is:

```text
C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf
SHA-256 d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59
bytes 36,903,140,320
```

The model is opened read-only and is never copied into the experiment. The
supplied upstream pack is also read-only. Source changes, builds, traces,
temporary files, and runs remain below `rankbounds_nvme_sealing_v1`.

## DD-002: evidence grade and current stage

Status: accepted.

The current activation dataset is an eight-sequence, 16-committed-token
screening stage. It covers all 40 layers and all eight selected experts per
token-layer record. It supports only
`genuine_activation_nvme_screening` claims.

The 64- and 256-token stages are optional gated expansions. They are not
silently treated as requirements already satisfied by the current screen.
Production timing, throughput, and deployment claims require separate
uninstrumented production-backend measurements.

Synthetic inputs are limited to correctness tests. They are never promoted to
Qwen activation or efficacy evidence.

## DD-003: source Q8_0 and base/residual contract

Status: accepted.

For each source Q8_0 block:

```text
scale = exact IEEE binary16 scale stored in the GGUF
code  = original signed int8 source code
W8    = float64(scale) * float64(code)
```

No floating approximation is requantized to create the target. Every base
codec must reconstruct the source code and dequantized value exactly under
this contract.

`high2_centered` is the current primary codec because it had the lowest
real-weight residual norms in the completed weight-only comparison. That is a
weight-stage choice, not evidence that it minimizes held-out repair traffic.

## DD-004: pinned trace backend and capture modes

Status: accepted for capture; prohibited for production timing.

The trace-only executable uses llama.cpp commit:

```text
0e4a0362239713ea95a6864a17a8de4b0ad90d62
```

It runs CPU-only with read-only mmap, no mlock, no warmup, batch one, and
ubatch one. The callback uses exact tensor-name filters, owned copies, a
bounded blocking writer, immutable output files, checksums, and zero-drop
requirements.

Two v2 capture modes are distinct:

- `compact` retains `x_gu`, selected expert IDs, routing weights, and `x_down`
  for screening.
- `calibration_full` additionally retains gate, up, down, and aggregate
  references. `swiglu_reference` is a byte-identical alias of the captured
  `x_down` semantic boundary.

Graph enumeration and capture-map approval precede tensor capture. Capture
maps are authenticated to the exact enumeration hashes and are not reused
blindly after a graph or backend change.

## DD-005: callback equivalence and backend arithmetic

Status: callback equivalence accepted; universal backend envelope
provisional.

Callback-disabled and callback-enabled runs compare committed token IDs,
final-output checksums, exact bits, absolute and relative differences, and
ULPs. Zero observed callback difference establishes equivalence for the
measured control only.

Observed calibration maxima are empirical observations, not universal
analytical error bounds. A sealing result that uses mathematical-reference
outputs must be labelled accordingly. A captured-backend sealing claim must
either reproduce the backend arithmetic or include a justified conservative
backend envelope. The trace build is not a timing backend.

## DD-006: target dtype and rounding

Status: accepted for the current capture.

The current capture declares float32 target outputs, and the current sealing
command therefore uses `TargetDtype=float32`. Float16 remains an available
experimental target only when the trace semantics and run configuration
explicitly agree.

Sealing uses IEEE round-to-nearest, ties-to-even rounding cells with explicit
midpoint inclusion. An inclusive interval seals a coordinate only when the
whole outward-rounded interval lies inside one rounding cell.

## DD-007: training split and basis construction

Status: accepted for the flat screening workflow.

Whole sequences are assigned to fixed train, validation, and test splits.
Activation bases are trained only from training sequences. Validation selects
an operating point before test occurrences are admitted.

The flat comparison includes activation PCA, residual SVD, joint greedy, and
a deterministic random control:

- When all accumulated rows fit the retained-row limit, PCA uses an exact
  thin-factor SVD instead of a dense eigendecomposition of a mostly
  rank-deficient Gram matrix. Missing null-space directions are completed
  deterministically.
- Residual SVD and joint greedy use a deterministic, expert-spread residual
  row sample. The current default is 64 rows per layer/projection. The sample
  seed, expert/row pairs, and sample-plan hash are recorded. This is an
  explicit approximation to the full residual population.
- Joint greedy updates candidate residuals and projected energies
  incrementally, reorthogonalizes in two passes, and verifies the final basis.

Tree/path selectors remain disabled until flat held-out screening results
justify their additional complexity. A selector may choose an inefficient
path but may never authorize a seal.

## DD-008: prepared cumulative-rank evaluation

Status: accepted mathematical implementation; scientific results pending the
run artifacts.

For one projection and basis method, the evaluator prepares `R @ P_max`,
coefficient-product error, coefficient encodings, and cumulative-rank
geometry once. Per activation it prepares `W0 @ x`, `R @ x`, basis
coordinates, and perpendicular norms once.

Tail row norms use a directed, conservative norm identity with an explicit
orthogonality-defect bound. The prepared path does not materialize full
represented or residual-tail matrices. It preserves the reference
evaluator's interval and fallback semantics and is tested against that
reference.

## DD-009: correctness authority and exact fallback

Status: accepted.

Only the interval and rounding-cell test authorizes a seal. Coefficient
precision, basis method, rank, selector, or cost model cannot override it.
Every unresolved row retains exact residual-row fallback.

Any source reconstruction mismatch, interval-containment failure, sealed-value
mismatch, exact-fallback mismatch, nonfinite interval, or routed aggregate
containment failure blocks the affected scientific conclusion.

## DD-010: byte and resource accounting

Status: accepted as accounting; production performance remains provisional.

Residual-row accounting distinguishes logical six-bit payload, packed bytes,
scale residency, aligned spans, and unique 4-KiB pages. Rank metadata includes
bases, coefficients, row scales, radii, selectors, masks, indices, headers,
alignment, and padding.

The Windows sampler uses typed Win32 memory, I/O, and system-memory APIs to
record working set, private commit, page faults, process transfer counters,
and available RAM. Process transfer counters are not relabelled as physical
NVMe traffic. Timing from this workflow remains low-memory experiment timing,
not production kernel timing.

## DD-011: immutable capture and resumable evaluation

Status: accepted.

Raw and v2 trace outputs are write-once. A repeated capture uses a new output
directory. Sealing runs checkpoint only at complete
layer/projection/expert-group boundaries.

Resume reconstructs the scientific choices from `resolved_config.json`,
verifies model, trace, split, and alignment contracts, and skips authenticated
completed groups. `MaxNewGroups` is operational only and is excluded from the
scientific fingerprint.

## DD-012: reporting discipline

Status: accepted.

Reports distinguish:

- mathematical-reference and captured-backend results;
- synthetic correctness tests and genuine activations;
- measured, derived, and modelled quantities;
- current 16-token screening and optional larger expansions;
- trace-build timing and uninstrumented production timing.

Header-only tables mean evidence unavailable. They are never interpreted as
zero measurements.

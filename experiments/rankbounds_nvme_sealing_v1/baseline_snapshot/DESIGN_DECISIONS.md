# Design Decisions

This file records contracts before scientific evaluation. Decisions marked
`provisional` must be resolved from measured diagnostics or captured backend
evidence before a scientific claim is allowed.

## DD-001: authoritative weight contract

Status: accepted.

`W8` is induced directly by each source GGUF Q8_0 block:

```text
scale = exact IEEE binary16 value stored in the block
code  = source signed int8 code
W8    = float64(scale) * float64(code)
```

The adapter preserves the original two scale bytes and all 32 signed code
bytes. It never requantizes a floating approximation to create the target.
Tensor shape, orientation, and expert packing are discovered from GGUF tensor
metadata and validated against routed-expert name patterns.

## DD-002: pluggable Q8FP2 base contract

Status: accepted interface. `high2_centered` is the primary **weight-only**
choice after T02; the production choice remains provisional until real-trace
sealing and traffic evidence exist.

Every codec maps a source signed code `q` to a two-bit resident symbol `p`, a
base code-unit value `b(p)`, and exact residual code units `e` such that
`b(p) + e == q` in float64. The original per-block Q8_0 scale is resident with
the base and is reused by the residual.

Initial exact codecs:

1. `high2_trunc`
   - `p = uint8(q) >> 6`
   - `b = int8(p << 6)` interpreted as `[-128, -64, 0, 64]`
   - `e = q - b`, in `[0, 63]`
2. `high2_centered`
   - same two-bit prefix `p`
   - `b = int8(p << 6) + 31.5`, yielding
     `[-96.5, -32.5, 31.5, 95.5]`
   - `e = q - b`, in `[-31.5, 31.5]`

Both residuals have 64 possibilities conditioned on the prefix and can be
encoded by the original low six bits. Reported bytes use actual bit-packing
sizes plus the shared scale bytes; they are not NumPy array storage sizes.

An optional four-level learned base is allowed only if its exact residual
encoding and byte count are defined. It is not selected by default.

Measured 2026-07-29 on 96 genuine expert matrices spanning layers
`0,13,26,39`, experts `0,1,31,63,127,191,254,255`, and all three
projections (100,663,296 weights per codec):

| codec | mean absolute residual | mean RMS residual | max absolute residual | mismatches |
| --- | ---: | ---: | ---: | ---: |
| `high2_centered` | 0.00312356 | 0.00378566 | 0.126892 | 0 |
| `four_level_exact_residual` | 0.00312647 | 0.00379052 | 0.128906 | 0 |
| `high2_trunc` | 0.00563089 | 0.00703817 | 0.253784 | 0 |

All three use the same 6-bit exact residual payload. The half-integer centred
prefix therefore wins the pre-trace residual-norm comparison. Held-out
sealing, selector, and total-traffic evidence may still change the production
choice.

## DD-003: reconstruction semantics

Status: accepted.

Validation has two layers:

1. code-unit identity for every inspected source code;
2. dequantized float64 identity after applying the exact stored binary16
   scale.

Any mismatch is blocking. The evaluator also records the maximum absolute
floating reconstruction error even when code identity succeeds.

## DD-004: target activation rounding

Status: provisional and configurable.

Mathematical-reference mode supports explicit IEEE round-to-nearest,
ties-to-even target dtypes `float16` and `float32`; the default is `float32`.
Rounding cells are computed from adjacent representable values. Midpoint
boundaries are closed only when the target value wins the ties-to-even rule.
An inclusive interval is sealed only when both endpoints satisfy those exact
open/closed boundary rules.

Backend mode must use the dtype and materialization point observed in a real
trace. It may not inherit the mathematical default silently. Float64 target
rounding is not required for the initial evaluator because exact midpoint
construction needs wider-than-float64 arithmetic.

## DD-005: arithmetic and interval semantics

Status: accepted for mathematical-reference mode; backend envelope
provisional.

- Reference dequantization and matvecs use float64.
- Bases are orthonormalized and checked in float64.
- Metadata reconstruction errors are measured elementwise and rounded
  outward.
- Tail radii use the residual row norm minus captured orthonormal coefficient
  energy, clamped only for a documented floating-point tolerance and rounded
  outward.
- Final lower/upper interval endpoints are rounded with `nextafter` toward
  negative/positive infinity.
- A captured backend either must be replayed to its declared tolerance or
  receive a measured conservative arithmetic envelope. Zero backend envelope
  is forbidden without agreement evidence.

## DD-006: coefficient precision

Status: accepted initial encoding.

- 4, 8, and 16 bits use per-row symmetric signed integer quantization.
- 32 bits stores IEEE float32 coefficients.
- `A_hat` is always decoded to float64 for mathematical-reference evaluation.
- `H >= abs(A - A_hat)` is formed with outward rounding.
- Encoded byte accounting includes quantized payload and required row scales.

Alternative production encodings may be added behind the same interface and
must report their own payload and error bounds.

## DD-007: SwiGLU intermediate

Status: provisional until captured.

Mathematical tests use explicit float64 `silu(g) * u`. Scientific backend
evaluation requires the exact machine values at the backend semantic boundary
after gate/up output materialization and nonlinear/product evaluation.
Recomputing those values with NumPy is not silently treated as backend exact.

## DD-008: trace format

Status: accepted interface.

Traces use:

- one UTF-8 JSON manifest with format version, model SHA-256, backend commit,
  kernel/arithmetic metadata, shard checksums, dtypes, and tensor semantics;
- immutable NumPy `.npz` shards split by sequence and/or layer;
- a record index carrying sample/sequence/token/domain/context/layer keys;
- arrays for `x_gu`, selected expert IDs, routing weights, gate/up/SwiGLU/down
  references, and aggregate reference.

The validator rejects a model-hash mismatch, missing mandatory arrays,
nonfinite values, invalid expert IDs, inconsistent shapes, duplicate record
keys, incomplete shard checksums, missing backend/kernel/arithmetic metadata,
undeclared or mismatched array dtypes, missing tensor semantics, a trace build
used for timing, a failed instrumented/uninstrumented output comparison, or
geometry inconsistent with the authoritative 40-layer/256-expert model.

The adapter and training/evaluation APIs are accepted interfaces. Concrete
trace-to-pilot orchestration remains provisional until a real T04 replay
establishes the backend arithmetic envelope; the blocker documents this
instead of assuming a zero envelope.

## DD-009: selector authority

Status: accepted.

Oracle, projection-only, preview, or learned selectors choose only which
sound interval to evaluate. A selector result never seals a value. Sealing is
authorized solely by the interval/rounding-cell test; unresolved coordinates
always retain exact residual-row fallback.

## DD-010: blocked-stage reporting

Status: accepted.

When real activations or a compatible trace backend are unavailable:

- T00-T02 and all valid infrastructure/tests are still produced;
- T03-T22 are emitted only as schema-correct empty CSVs or clearly marked
  unavailable summaries, never with synthetic science values;
- `BLOCKED_REAL_QWEN.md` names the missing resource and exact next action;
- `REPORT.md` separates completed real-weight evidence from blocked
  activation-dependent evidence.

# Evidence boundary

## What is authenticated

The smoke manifest and every declared raw file and per-record payload span were
hashed read-only. The audit verified 174 callback tensors totalling 21,111,260
bytes and five callback-invisible replay inputs totalling 5,152 bytes. No
records were dropped. The trace contains complete local routed-DOWN inputs and
outputs for layers 38 and 39.

Instrumentation equivalence is 15/15 exact with maximum absolute error,
relative error, and ULP equal to zero. Seven enabled-arm relationships were
independently recomputed from locally present raw payloads. The callback-
disabled raw payload files are not present in this checkout; their remaining
comparisons and four zero-drop queue facts are authenticated through the
immutable source-run artifacts. This limitation is recorded rather than
presented as a second raw reproduction.

## Grade labels

- Grade A: captured backend tensors, trace authentication, instrumentation
  equivalence, cache alignment, and exact reproduction of captured float32
  add/reduction nodes.
- Grade B: continuous mathematical diagnostics which may use exact residuals
  or unavailable oracle quantities. They are not deployable.
- Grade B1: exact-activation local mathematical certificates targeting the
  continuous contract.
- Grade B2: requires runtime values/static metadata covering all 2,048 rows
  and exact continuous hidden-vector merging. Gate A alone does not grant it.
- Grade C: requires actual stored backend words, exact accumulation/reduction
  and residual-add order, and an authoritative sparse-Q8 row fallback. It is
  not granted until the row kernel and complete mixed vectors pass.

## Gate-A scope

Gate A PASS permits the local DOWN experiment to use genuine authenticated
`x_down`, route IDs/order, route weights, ordered residual/shared components,
routed aggregates, and post-add float32 words. It does not turn empirical
equality into a universal proof, does not authorize a VJP, and does not prove
the future GPU sparse-row kernel.

The source `genuine-20260802-07` directory remains immutable and keeps its
original pre-Gate-A labels. This experiment authenticates its numerical
telemetry and applies a separately frozen a-priori contract, writing a new
decision below the new work directory.

## CPU/GPU separation

NumPy/model replay used to authenticate Gate A and cache alignment is offline
CPU scientific reference work. It must never be cited as the intended runtime.
The deployment call graph assigns expert row dots, bounds, compaction, signed
refinement, Q8 repair, routed aggregation, and residual addition to the GPU.
The executed A100 PyTorch pilot is Grade A instrumentation: it confirms that
its expert matrix arithmetic ran on CUDA and reproduces the dense ambiguity
geometry, but its bounds are not directed and its continuous Q8 construction
is not the pinned backend row operation. It therefore does not grant Grade C.

## Fail-closed rules

Missing trace data, missing alignment, unbound model/source hashes, absent
metrics, nonfinite values, or an unknown operation produce `BLOCKED` or
`FAIL`. A null decision is never a pass. Grade B2/C claims remain blocked until
their own containment, false-seal, fallback, and mixed-vector audits pass.

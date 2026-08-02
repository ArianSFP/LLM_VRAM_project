# Evidence boundary

- Grade A: empirical shadow agreement only; never a certificate.
- Grade B: nominal directional oracle using exact nominal VJPs or residual
  effects; never rigorous.
- Grade B1: exact-activation local oracle that resets to authoritative
  activations at every uncertain site; never deployable.
- Grade B2_FR: rigorous suffix propagation conditioned on a fixed
  authenticated route.
- Grade B2: complete suffix uncertainty, complete vocabulary, router top-k
  stability, and strict ties.
- Grade C: authoritative dynamic-Q8 certification; out of scope.

Unavailable values remain unavailable. Numeric zero is never substituted.
Target labels do not select proof paths. Top-K competitor results are labelled
incomplete-vocabulary. Held-out results remain absent until separately
authorized.

## Provenance boundary

The parent scientific checkpoint
`f957a5f78faa1cf66cfbec487daf4590e0b1956b`, the immediate read-only source
experiment `39206f5afaf96474f6edb5bbb7c2bc831c4e88ac`, and the tested implementation
head `ae5a9b045c56b1c15688aa7bb64c6414aa2582fa` are separate identities. The
new head is a strict two-commit descendant of the source experiment; neither
source commit was rewritten.

The authoritative model identity is
`d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`.

## Trace and instrumentation boundary

The callback-disabled/callback-enabled comparison is authenticated and exact:
15 of 15 retained, callback, and direct comparisons passed with zero absolute,
relative, and ULP error and zero dropped records. This authorizes the callback
instrumentation itself.

Capture `replay-inputs-20260802-01` is a genuine, authenticated,
replay-input-complete one-token trace. Its recovered retained-reference files
were constructed solely from byte-identical authenticated callback slices and
match the immutable whole-file manifest identities. No tensor value was
synthesized.

Instrumentation authorization does not imply replay authorization.

## Replay boundary

Run `genuine-20260802-07` uses genuine authenticated inputs and compares a
continuous dequantized-Q8 float64 replay with captured empirical-backend
boundaries. It passed 67 gross semantic sentinels for eight requested
output-head rows, but no scale-aware Gate-A threshold was selected. It is
therefore labelled
`not_applicable_pre_gate_a_semantic_diagnostic`, not Grade A, B, B1, B2_FR,
or B2. Gate A remains false and scientific use remains disabled.

The 67 finite observed discrepancies are neither Gate-A tolerances nor
universal arithmetic bounds. The replay covered only 8 of 248,320 output rows,
so it provides no complete-vocabulary evidence. The one-token nominal route
sets match, but layer-39 route order differs; neither fact is a router-stability
certificate.

## VJP boundary

The manual suffix VJP has deterministic controlled validation, including one
independent PyTorch 2.8.0 float64 autograd test on the remote CPU. The sealed
factory also ran on the authenticated one-token capture and produced 12
finite-difference step records for candidate 11 versus competitor 1528. Its
best-step maximum relative errors were `5.019861901622943e-09` for a sampled
suffix coordinate and `9.699879591217868e-10` for a suffix direction. Those
are pre-Gate-A nominal diagnostics only: thresholds were disabled, no pass
decision was made, and scientific use remained false. They do not establish a
Grade-B VJP or pass Gate A.

The retrieved run CSV is preserved byte-for-byte as authenticated raw remote
evidence. The canonical final-report copy adds the required provenance,
split, layer, projection, route, containment, and held-out identity columns
without changing any diagnostic numeric field.

The VJP contract holds authenticated prior cache rows as float16 constants but
treats the current K/V edge as unrounded continuous float64. This differs from
the empirical replay forward that includes the current row in a float16 cache.
A dedicated authenticated
`rankbounds-vjp-empirical-cache-forward-alignment-v1` artifact is required
before empirical Gate-A evidence can be reused for the VJP forward. No
straight-through estimator or derivative of the literal float16 cast is
claimed.

## K=2 oracle boundary

The K=2 input/result v2 boundary is currently a controlled-fixture boundary.
It opens and hashes controlled replay and VJP evidence, persists
`source_parent_commit`, `source_experiment_head`, and `new_experiment_head`
separately, and cross-binds per-record candidate identities, aggregate and
selected-output q arrays, captured materialized down inputs, base margins, and
the deterministic base-codec digest. Base-only clearance is unavailable rather
than inferred from exact local effects.

For controlled tests, selected base and residual arrays are deterministically
rederived from opened authoritative projection bytes and compared byte for
byte; any coherent alternative decomposition is rejected. The genuine oracle
path remains hard-blocked before records or traffic because no authenticated
genuine oracle record builder and GGUF-bound projection export is available.
Its current result can only be
`controlled_fixture_complete_science_blocked`.

This oracle limitation is distinct from the sealed genuine suffix-VJP factory.
The factory may execute in explicitly pre-Gate-A diagnostic mode, as the
sealed 12-record run did. Scientific authorization or promotion to Grade B is
blocked until external Gate-A replay evidence, authenticated inputs, and the
dedicated cache-forward alignment artifact are all present. Neither component
supplies a genuine K=2 result today.

Symmetric joint two-layer controlled refinement cannot measure adaptive layer
traffic dominance. An apparent 50/50 split is not a measurement and is never
used to pass the traffic-dominance gate.

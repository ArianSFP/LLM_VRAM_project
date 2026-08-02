# Limitations

- The inherited trace corpus remains layer-39-only and is unsuitable for K=2.
  It is a historical input, not the fresh trace result.
- A fresh genuine replay-input-complete layer-38-to-39 trace now exists, but it
  contains only one teacher-forced smoke token. It cannot support calibration,
  screening, confidence intervals, basis training, or held-out claims.
- The Linux trace backend passed callback-disabled/callback-enabled
  instrumentation equivalence exactly: 15/15 comparisons, zero error, and zero
  dropped records. This authorizes the instrumentation, not the offline replay.
- Replay `genuine-20260802-07` is a pre-Gate-A continuous float64 semantic
  diagnostic. Its 67 gross sentinels are not scale-aware Gate-A thresholds or
  universal arithmetic bounds, and only 8 of 248,320 output-head rows were
  replayed.
- The layer-38 nominal route set and order match. The layer-39 set matches but
  order differs: captured `[250, 248, 9, 246, 1, 92, 75, 241]`, continuous
  `[250, 9, 248, 246, 1, 92, 75, 241]`. Neither nominal comparison certifies
  route stability under uncertainty.
- The continuous dequantized-Q8 float64 replay and captured empirical backend
  use different arithmetic contracts. Finite observed discrepancies cannot be
  promoted to universal error bounds.
- The manual suffix VJP passes deterministic controlled tests, including an
  independent remote PyTorch float64 autograd test. A sealed authenticated
  one-token diagnostic also produced 12 genuine-capture finite-difference
  records, with thresholds disabled and no pass decision. Because Gate A and
  the dedicated cache-forward alignment remain false/absent, this is not a
  scientific Grade-B VJP result.
- The VJP forward treats authenticated prior K/V cache rows as float16
  constants and the current K/V row as an unrounded continuous edge. A
  dedicated empirical-float16 versus unrounded-current cache-forward alignment
  artifact is required before any empirical Gate-A evidence can be reused.
- The K=2 oracle schema/result v2 remains controlled-fixture-ready only. It has
  no authenticated genuine oracle-record builder or direct projection-export-
  to-GGUF binding, so genuine evaluation stops before records and traffic.
- Grade B1 exact-activation results, if later produced, reset hidden state and
  are neither rigorous nor deployable.
- Symmetric joint layer refinement cannot measure which layer would dominate
  an adaptive proof stream. A 50/50 split is explicitly non-evaluable rather
  than treated as a pass.
- Fixed-route Grade B2_FR conditions on the route. Deployable Grade B2 also
  requires a layer-39 route certificate, complete-vocabulary coverage, and
  strict tie handling.
- No scientifically authorized, thresholded Grade-B VJP pass, K=2 oracle
  statistic, asymmetric final-MoE sweep, signed-SwiGLU scientific result,
  dynamic-adjoint result, rigorous suffix propagation, route certificate, or
  complete-vocabulary certificate exists yet. The authenticated one-token
  finite-difference run is pre-Gate-A diagnostic evidence only.
- Proof bytes, proof ratios, certification rates, containment failures, and
  false certificates are not evaluated. They are unavailable, not zero.
- The local suite passed 294 tests and explicitly skipped two: the identical
  PyTorch-dependent test passed remotely, while this Windows account could not
  create the symlink fixture. The symlink/reparse rejection remains
  implemented, but that fixture path was not exercised locally.
- No artifact is currently remote-only. The authoritative model and complete
  one-token trace exist locally; persistent mirrors remain on the 600 GB
  network volume.
- The start and completion isolation snapshots passed. The final comparison
  found zero failures, zero warnings, and no committed path outside WORK_DIR.
- Approved fallback Pod `ybg590yz3srvx5` is stopped (`EXITED`), so GPU billing
  is inactive. The 600 GB network volume is intentionally retained and its
  storage billing continues.
- Dynamic-Q8 Grade C, all-40-layer uncertainty, sampling, production CUDA
  kernels, PCIe scheduling, and production token-rate claims are out of scope.
- The held-out payload is closed until code and one validation operating point
  are frozen. An unavailable result remains unavailable, not zero.

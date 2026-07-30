# Changelog

- Fixed final provenance atomic JSON replacement on Windows PowerShell by
  using an explicit same-directory backup path and guaranteed temporary-file
  cleanup. This preserves atomic replacement without relying on a runtime
  accepting a null `File.Replace` backup argument.
- Final report staging now emits authenticated cross-run backend calibration
  and callback-equivalence rows at both their canonical required-table paths
  and provenance-oriented `tables/study/` paths. The report validator accepts
  the separately authenticated calibration-manifest SHA only for those
  calibration tables, preventing valid exact-equivalence evidence from being
  mistaken for a missing backend comparison.
- Fixed the final Git isolation audit on Windows to exclude `WORK_DIR` with
  Git pathspecs. This avoids misclassifying quoted in-scope paths containing
  spaces as untracked paths outside the experiment.
- Fixed the genuine full-rank down-check preflight to follow the trace-v2
  validator's raise-on-failure contract, require complete compact all-layer
  evidence explicitly, and record the validated trace summary in its output.
- The full-rank check now records the actual Gram defect, the validation
  tolerance, and an explicit orthonormality-validation flag separately from
  the conservative floating-point defect envelope. Final consolidation uses
  the validated actual defect and fails closed when those fields are absent.

## Held-out distance-to-seal diagnostic

- Added a post-selection held-out rank curve over ranks 0, 4, 8, 16, 32,
  and 64. The codec and basis method remain fixed by validation; the curve is
  explicitly excluded from operating-point selection.
- Added exact target-cell endpoint-deficit accounting for every unresolved
  row. It reports interval protrusion in absolute units, local target ULPs,
  and target-cell widths, and separately flags centres that do not round to
  the authoritative target cell and therefore cannot be rescued by shrinking
  the radius around the same centre.
- Added exact near-seal threshold counts and a compact mergeable log2
  histogram, allowing held-out p50/p90/p95/p99 deficit reporting without
  retaining enormous row-level activation-derived arrays.
- The final report now authenticates the number of training activation
  samples per layer and labels the data-supported activation-PCA rank. In the
  16-token screen this is at most 8 directions for gate/up and 64 for down;
  higher gate/up directions are deterministic orthonormal completion and are
  not presented as a well-trained high-rank PCA result.
- The held-out diagnostic evaluates both the validation-selected coefficient
  precision and the exact-float64 coefficient research control. It does not
  alter the previously declared mathematical bound evaluator or invalidate
  completed validation checkpoints.
- Added the same target-cell deficit payload to the routed-down aggregate
  screen so aggregate misses can be compared with per-expert down misses.
- Added a hard completion gate to the primary and supplemental
  postprocessors. Partial output requires an explicit diagnostics-only flag
  and is relabelled `diagnostic_partial_non_efficacy`.
- Added an external, assumption-labelled five-scenario memory-residency
  contract so eventual RAM/VRAM accounting does not retroactively alter the
  scientific run configuration.
- Reworked supplemental postprocessing to spill authenticated observations
  and high-cardinality rows to experiment-local SQLite files, stream pooled
  seal-deficit populations in bounded batches, and stop before a 22-GiB
  working-set breach. Scratch databases now close unconditionally on errors.
- The supplemental validator admits at most four binary64 ULPs of
  mean-versus-extrema summary roundoff; departures of five ULPs or more remain
  blocking validation failures.
- Final soundness consolidation now hashes each source artifact once per
  pass, deduplicates repeated artifact/hash/note references, and pre-indexes
  the legacy layer/expert lookups. This removes pathological repeated hashing
  of the 239-MiB audit and quadratic scans without changing the consolidated
  counts or statuses.
- Made final provenance hash the authoritative model unconditionally, use
  command-scoped Git safe-directory settings, include package/vendor/tool
  sources, and compare upstream modification timestamps as well as hashes and
  sizes.

## Exact-zero analytical tightening

- Tightened the float64 matvec and matrix-product envelopes to return an
  exact zero magnitude error when every product in the corresponding dot
  product is provably zero.
- Tightened outward interval construction for an exactly zero radius so that
  the point interval is not spuriously expanded by one binary64 subnormal.
- Bumped the prepared evaluator identifier to
  `prepared_bounds_norm_identity_exact_zero_ideal_control_v4`.
- Added an exact-coefficient `ideal_geometry` control at every requested
  rank. It uses the same genuine activation and cumulative basis but only the
  mathematically necessary residual-tail radius, with arithmetic and backend
  terms excluded and empirical interval/rounded-value checks recorded
  separately.
- Retained the interrupted v2 validation checkpoints as an audit artifact;
  they are not used for efficacy results because their generic underflow
  allowance pessimistically classified structurally zero model rows as
  unresolved.

## v1 — isolated NVMe sealing experiment

All changes below are confined to
`experiments/rankbounds_nvme_sealing_v1`. The upstream reference remains
unchanged.

- Renamed the editable Python package from `rankbounds` to
  `rankbounds_nvme`; copied upstream tests import the isolated namespace.
- Retained the upstream GGUF v2/v3 reader, source-preserving Q8_0 mapping,
  codecs, rounding cells, interval bounds, basis methods, diagnostics,
  evaluation helpers, and T00–T22 schemas.
- Added exact-float64 coefficient metadata as the research control
  (`coefficient_precision=64`).
- Separated `backend_error` from conservative float64 arithmetic error and
  included it exactly once in the total interval radius.
- Added streaming Gram/covariance basis construction, a deterministic random
  orthonormal control, chunked residual-row accumulation, and immutable basis
  checkpoints.
- Added deterministic, expert-spread residual-row sampling for residual SVD
  and joint-basis construction. The current default is 64 rows per
  layer/projection; the seed, sampled expert/row pairs, and sample-plan hash
  are recorded so the approximation is reproducible and not presented as a
  full-population residual Gram.
- Added exact thin-factor PCA for retained low-row accumulators, avoiding a
  dense eigendecomposition of a mostly rank-deficient 2048-wide Gram. Ranks
  beyond the measured subspace receive a deterministic orthonormal
  completion.
- Changed joint greedy basis construction to update candidate residuals and
  projected energies incrementally, with two-pass reorthogonalization and a
  final orthonormality check.
- Added strict whole-sequence corpus/split validation and a training-only
  basis guard.
- Added `rankbounds-qwen-trace-v2`, with compact and `calibration_full` modes,
  write-once checksummed NPZ shards, raw dtype/stride declarations, v1 reading,
  semantic checks, full-layer checks, and a projection/expert occurrence index.
- Added an authenticated raw-capture assembler for the trace-only C++ backend.
- Added callback-disabled/enabled checksum, exact-bit, absolute, relative, and
  ULP comparison helpers. Empirical differences are not promoted to universal
  error bounds.
- Added one-projection-at-a-time Q8 loading, ordered out-of-core evaluation,
  atomic group checkpoints, deterministic resume, Windows resource sampling,
  and a conservative memory guard.
- Added a prepared cumulative-rank evaluator that caches group geometry,
  `R @ P_max`, coefficient errors and encodings, and activation-dependent
  products. Conservative tail norms use a directed norm identity with an
  orthogonality-defect bound, without materializing represented or residual
  tail matrices.
- Fixed the Windows resource sampler to use typed Win32 memory, process-I/O,
  and system-memory structures and signatures. It reports working set,
  private commit, page faults, process transfer counters, and available RAM
  on a best-effort basis; process counters are not called physical NVMe I/O.
- Added byte-accurate six-bit residual-row accounting for logical payload,
  packed bytes, scale dependency, aligned spans, and unique 4-KiB pages.
- Added encoded rank-metadata accounting for basis, coefficients, row scales,
  radii, selectors, masks, indices, headers, alignment, and padding.
- Added oracle action accounting that keeps bytes, host MACs, and measured time
  as separate resources.
- Added sequence-clustered bootstrap/statistical and plot helpers; the default
  bootstrap count is 2,000.
- Added explicit evidence grades, progressive stop rules, and conservative
  primary-verdict logic.
- Added a trace-only llama.cpp executable using the pinned commit's actual
  `llama_context_params.cb_eval` API, an exact-name ask filter, owned callback
  copies, and a bounded blocking writer with zero-drop accounting.

No tree/path selector is enabled for efficacy work until flat held-out results
justify it. No selected-expert split cache is created by default because it
would add storage without evidence of a benefit.

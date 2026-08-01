# Candidate-major direct-pair certification

This experiment asks whether a runtime-observable shadow candidate can support a complete, fail-closed vocabulary certificate using candidate-major direct-pair residual metadata, followed only by progressively refined signed direct-D rows for the surviving competitors.

The scope is mathematical token certification for the continuous dequantized-Q8, final-selected-routed-expert-down-only contract. It does not implement a CPU repair relay, speculative verification, MTP, GPU kernels, PCIe scheduling, or a production inference runtime.

## Authenticated inputs

- Source branch: `agent/rankbounds-survivor-signed-certificate-v1`
- Source commit: `013917e61d733e1a2dbfd2603b1314a10a47d8a0`
- Model SHA-256: `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`
- Folded output-head SHA-256: `b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e`
- Split: 8 train sequences / 64 positions, 4 validation sequences / 32 positions, 4 test sequences / 32 positions

The source experiments, traces, folded-head database, and GGUF are read-only inputs. New outputs belong only beneath this directory.

## Current state

Baseline authentication and the one-position and four-position validation pilots completed. Both pilots reported zero containment failures and zero false certificates. The four-position pilot selected width one as the tightest bound, with survivor p50/p95/maximum of 2/4/4, but width one required approximately 3.79 GiB of logical metadata traffic per token. These are pilot observations, not final held-out validation conclusions.

The complete 32-position validation, survivor direct-D cascade, final selection, and clustered confidence intervals must complete before a primary verdict is issued. The test split remains closed.

## Main commands

```powershell
scripts\verify_inputs.ps1
scripts\reproduce_baseline.ps1
scripts\run_one_token_pilot.ps1
scripts\run_four_token_pilot.ps1
scripts\run_full_vocabulary_bounds.ps1
```

Once validation has a hash-bound completion checkpoint, the remaining fixed
validation chain can be authenticated and staged with:

```powershell
scripts\run_combined_cascade.ps1
scripts\train_metric_library.ps1
```

The combined wrapper refuses to relaunch a partial or actively owned run. The
metric command is a controlled Grade-B diagnostic and is never a Grade-B2
certificate source without separately materialized complete-vocabulary metric
metadata.

After completed validation and cascade runs have written authenticated summaries and table hashes:

```powershell
scripts\generate_report.ps1
```

The reporter consumes only completed WORK_DIR-local runs, checks every declared table hash, writes every required table and SVG, and marks unavailable stages explicitly as `not_run`. It must not be run against an actively changing validation directory.

Test opening is a separate, fail-closed operation. It is forbidden until the validation operating point is frozen and all predeclared gates pass.

`scripts/freeze_operating_point.ps1` derives a separate validation selection
artifact when `-Selection` is omitted. It authenticates the coarse scan under
`runs/validation` and the signed-D cascade under
`runs/validation_survivor_direct_d`; it never rewrites either run. Passing
`-AuthorizeTest` is the explicit one-time authorization. The subsequent
`scripts/run_frozen_test.ps1` has no runner override and invokes only the
hash-bound, preflighted frozen test executor.

## Layout

- `config/`: frozen method, split, and access policy
- `provenance/`: input verification and before/after isolation manifests
- `src/`: outward-arithmetic construction, scans, refinements, accounting, and reporting
- `tests/`: controlled mathematical, access-boundary, and reporting tests
- `runs/`: immutable run records with configs, provenance, summaries, tables, plots, checkpoints, logs, and failures
- `databases/`: candidate-major pilot metadata
- `artifacts/`: authenticated inventories and compact summaries
- `plots/`: final required SVG copies generated from final-report tables
- `tmp/`: WORK_DIR-local temporary and test files

See [MATHEMATICAL_CONTRACT.md](MATHEMATICAL_CONTRACT.md), [EVIDENCE_BOUNDARY.md](EVIDENCE_BOUNDARY.md), and [DATABASE_FORMAT.md](DATABASE_FORMAT.md) before interpreting any result.

# Real-Qwen Rank-Bound Evaluator

This repository contains a dependency-light, source-preserving evaluator for
Qwen3.6-35B-A3B Q8_0 routed-expert projections.

Implemented and verified:

- safe GGUF v2/v3 parsing and exact tensor addressing;
- raw Q8_0 binary16 scale bits and signed int8 codes;
- exact two-bit-base/six-bit-residual codecs;
- float64 mathematical-reference rank/tail intervals;
- exact float16/float32 ties-to-even rounding cells;
- exact unresolved-row fallback and routed aggregate intervals;
- fixed basis/tree/trace interfaces;
- exact T00-T22 schemas;
- real model T00-T02 and memory/soundness diagnostics.

No real Qwen sealing statistic is emitted without a genuine trace from the
same GGUF. See `BLOCKED_REAL_QWEN.md` for the current activation-trace blocker.

## Quick verification

From this directory in PowerShell:

```powershell
$py = "C:\Users\arian\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
& $py -m rankbounds.cli self-test
& $py -m rankbounds.cli inspect-model
```

Reproduce the real-weight run:

```powershell
& $py -m rankbounds.cli run-weight-stage `
  --output "runs\real_qwen_weight_pilot"
```

The command verifies the complete model SHA-256 by default. Results are under
`runs/real_qwen_weight_pilot`, including `REPORT.md`, `summary.json`,
`model_inventory.csv`, and all T00-T22 CSVs.

Validate a future genuine trace:

```powershell
& $py -m rankbounds.cli trace-check `
  --manifest "C:\path\to\manifest.json" `
  --model-sha256 "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
```

## Evidence boundary

Synthetic matrices and activations are used only for unit/soundness tests.
The current report contains real model provenance, real tensor inventory, and
real Q8FP2 residual measurements, but no fabricated `u_g`, `u_u`,
`u_d_expert`, or `u_d_aggregate`.


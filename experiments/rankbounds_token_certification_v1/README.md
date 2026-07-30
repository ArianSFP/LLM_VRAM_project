# Progressive rank-band token certification

This isolated experiment tests whether progressive Q8FP2 residual-rank
corrections can prove the greedy token of the authoritative Q8_0 model more
economically than exact hidden-coordinate sealing.

The experiment is deliberately fail-closed:

- evidence grades A and B never issue mathematical certificates;
- a certificate requires strict positive slack and complete vocabulary
  coverage;
- empirical backend envelopes remain Grade D;
- no test sequence is used to learn a basis or choose an operating point;
- a token certificate is never treated as an exact-state certificate.

## Isolation

All generated material lives below this directory. The two predecessor
experiments are immutable inputs. `provenance/upstream_before.json` records
recursive per-file SHA-256 values and deterministic tree hashes;
`scripts/verify_isolation.ps1` creates and compares the after-manifest.

No experiment branch is created because changing repository `.git` state
would itself write outside `WORK_DIR`.

## Reproducible entry points

Run commands from this directory in Windows PowerShell:

```powershell
.\scripts\bootstrap_workspace.ps1
.\scripts\verify_model.ps1
.\scripts\inspect_existing_traces.ps1
.\scripts\capture_token_certificate_trace.ps1 -Action SelfTest
.\scripts\capture_token_certificate_trace.ps1 -Action Capture `
  -SequenceId prose_train_01 -MaxCommittedTokens 1 `
  -OutputDir traces\smoke_level0_prose_train_01
.\scripts\run_empirical_headroom.ps1
.\scripts\run_nominal_vjp_oracle.ps1
.\scripts\run_final_down_certificate.ps1
.\scripts\run_final_moe_certificate.ps1
.\scripts\run_suffix_depth_sweep.ps1
.\scripts\run_cpu_repair_relay.ps1
.\scripts\generate_report.ps1 -RunId 20260730T124800Z_token_certification_pilot
.\scripts\verify_isolation.ps1
```

Scripts stop with an explicit blocker when their scientific prerequisites are
absent. They do not convert unavailable evidence into a measured zero.

## Layout

- `config/`: immutable run contracts and rank schedules.
- `corpus/`: 16 genuine teacher-forced sequences and whole-sequence splits.
- `provenance/`: model, source, trace, environment, and isolation hashes.
- `src/`, `tests/`: certificate mathematics, low-memory model readers, trace
  validation, stage engines, and controlled tests.
- `traces/`: immutable genuine activation shards.
- `runs/`: resolved configs, checkpoints, tables, plots, logs, and reports.
- `artifacts/`: cross-run inventories and audits.
- `tmp/`, `build/`: local temporary and build products.

See [MATHEMATICAL_CONTRACT.md](MATHEMATICAL_CONTRACT.md) for the soundness
contract and [REPORT.md](REPORT.md) for the measured result.

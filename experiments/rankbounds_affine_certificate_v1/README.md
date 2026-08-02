# Rank-bounds affine certificate follow-up

This isolated experiment follows source commit
`330917c6e998a821d75c1943feef735595e513a5`. It asks why the final-down
nominal directional radius is much larger than the observed token-margin
error, and whether token-directed bases or signed affine representations close
that gap at a plausible storage and compute cost.

## Decision

**Primary verdict: `ECONOMICALLY INEFFECTIVE`.** The dominant loss is
within-expert Cauchy–Schwarz angle loss. A width-one coordinate oracle raises
validation nominal token clearance from 3/32 to 14/32, demonstrating geometric
headroom, but requires full-coordinate information. New learned right bases
did not pass the expansion rule. The shared two-sided affine core cleared 0/32
tokens at every tested rank pair because its Frobenius-bounded bilinear
cross-tail dominated. No new-method test evaluation was authorized, and no
Grade-C certificate is claimed.

The authoritative Q8 model and all source traces are opened read-only. New
work is confined to this directory. Trace payloads are reused in place rather
than copied; the approximately 316 MiB raw tensor/logit data remain available
in the source experiment for external audit.

## Evidence boundary

The source model's exact token agreement is Grade A
(`empirical_shadow_agreement`). Continuous float64 final-RMSNorm and
dequantized-Q8 unembedding calculations are Grade B
(`nominal_vjp_oracle`). Sound rank, block, SVD, and affine-set geometry inside
that continuous surrogate is Grade B2 (`nominal_affine_geometry`). Neither B
nor B2 is a token certificate.

Grade C is unavailable unless the complete authoritative suffix is enclosed:
routed F32 aggregation, residual arithmetic, the actual RMSNorm kernel,
uncertain-state dynamic Q8 quantization, Q8 output dots, and all vocabulary
competitors. This experiment never converts unavailable Grade-C rates to zero.

## Reproduce

From PowerShell:

```powershell
.\scripts\verify_inputs.ps1
.\scripts\reproduce_baseline.ps1
.\scripts\run_gap_decomposition.ps1
.\scripts\run_basis_screen.ps1
.\scripts\run_blockwise_screen.ps1
.\scripts\run_svd_generator_screen.ps1
.\scripts\run_affine_core_screen.ps1
.\scripts\generate_report.ps1
.\scripts\verify_isolation.ps1
```

Each stage wrapper exits non-zero when its implementation is unavailable or a
prerequisite failed. It does not manufacture a successful row.

## Test split gate

Training builds dictionaries and bases. Validation selects a method and applies
the predetermined thresholds. Test evaluation is forbidden until:

1. validation tables exist and report zero containment failures;
2. a selection artifact explicitly passes clearance, rank, and economic stop
   rules;
3. `scripts/freeze_operating_point.ps1` writes and hashes the frozen method,
   code tree, source trace, and train/validation tables;
4. `scripts/run_frozen_test.ps1` verifies that freeze.

The default frozen-test command fails closed.

The completed validation stop rule was:

- learned-basis improvement below 2× and no material rank≤32 clearance gain;
- per-expert SVD expansion stopped before opening weights;
- shared affine-core clearance 0%, below the 50% screening gate;
- test remained closed.

The recommended next system experiment is a CPU exact-repair relay. A
validation-only non-authoritative Python float64 microbenchmark measured
49.61 ms/expert on 16 frequent-expert cases and models 396.9 ms for eight
experts. Its mixed page-cache state and unavailable physical NVMe counts make
it `low_memory_nvme_experiment_timing`, not production timing.

## Result conventions

Every missing stage table has a schema and one row marked
`measurement_state=not_measured`. This means unavailable, not a measured zero.
Plots state evidence grade, split, sample count, rank/configuration, and
oracle/deployability status.

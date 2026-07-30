# Rigorous suffix build blocker

No genuine whole-token `rigorous_suffix_certificate` is authorized.

The Grade-C boundary is first blocked by the absence of a source-pinned
analytical contract for the routed per-slot F32 multiplication, slot
aggregation, routed-plus-shared addition, and FFN-plus-residual addition.
Those operations have a separate zero-mismatch genuine Grade-D graph-order
audit, but empirical equality is not an analytical rounding bound.

Assuming those preceding operations are enclosed, the first known unsupported
final-head operation is the pinned final RMSNorm F32 square before its double
accumulation. A complete contract must then cover the reduction, mean,
epsilon addition, `sqrtf`, reciprocal, F32 scaling, F32 norm weight,
uncertain-state dynamic Q8_0 quantization, and all 248,320 Q8 output dots.

The current `Q8MatrixRows.matvec_rounding_error` reduction was strengthened,
but that shadow-computation term does not solve the authoritative backend
contract above.

After implementing and testing those operations, the exact local command to
re-run final-down certification is:

```powershell
.\scripts\run_final_down_certificate.ps1
```

The exact commands for the deliberately gated later stages are:

```powershell
.\scripts\run_final_moe_certificate.ps1
.\scripts\run_suffix_depth_sweep.ps1
.\scripts\run_cpu_repair_relay.ps1
```

Do not resume by substituting the continuous nominal VJP for nonlinear or
finite-precision uncertainty.

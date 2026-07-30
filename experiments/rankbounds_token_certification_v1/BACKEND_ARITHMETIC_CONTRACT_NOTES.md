# Backend arithmetic contract

This note fixes the target semantics for the pinned Windows CPU backend. It
does not by itself authorize a whole-token Grade-C certificate.

## Pinned projection path

The audited path is llama.cpp commit
`0e4a0362239713ea95a6864a17a8de4b0ad90d62`, built CPU-only with
`GGML_NATIVE=OFF`, `GGML_CPU_REPACK=OFF`, AVX2/FMA enabled, and used with one
compute thread. For Q8_0 weights, `MUL_MAT_ID` dynamically quantizes its F32
input with the x86 `quantize_row_q8_0` implementation and dispatches
`ggml_vec_dot_q8_0_q8_0`.

For each 32-value activation block, the dynamic quantizer:

1. finds the block maximum absolute F32 value;
2. stores `float16(amax / 127.0f)` with ties-to-even conversion;
3. forms codes with the separately rounded F32 reciprocal `127.0f / amax`;
4. rounds codes to nearest, ties to even.

`reconstruct_dynamic_q8_0_x86()` in
`src/backend_contract.py` exposes the resulting scale bits, int8 codes, exact
F32 reconstructed values, exact F64 values, raw-source error, and
reconstruction error. The reconstruction error is zero: a binary16 scale
times an int8 code has at most 19 significant bits and is exactly
representable in binary32.

## Two different error envelopes

These quantities must not be conflated.

For a shadow evaluated on the exact reconstructed dynamic activation
`q8(x)`, activation quantization is shared target semantics. Its
projection-backend discrepancy is

```text
B_shared_q8 =
    B_q8_reproduction
  + B_scale_product
  + B_FMA
  + B_horizontal_sum.
```

Here `B_q8_reproduction = 0` and `B_scale_product = 0`. A product of two
finite binary16 scales has at most 22 significant bits and is normal in
binary32 for this format, so that product is exact. The nonzero terms cover
the pinned sequence of one binary32 FMA per block in each of eight lanes and
the three-level `hsum_float_8` addition tree. Every scalar upper-bound
operation is rounded outward.

Only a comparison to the original raw F32 activation additionally needs

```text
B_raw_activation =
  sum_i |W_i| |x_i - q8(x)_i|.

B_raw_x_reference = B_raw_activation + B_shared_q8.
```

`B_raw_activation` is not backend discrepancy for a q8(x)-semantic rank
shadow. Adding it there would double-count an operation already shared with
the authoritative target.

## Genuine-activation validation

Corrected run `20260730T144000Z_backend_shared_q8_contract_v2` checked two genuine
sequences, four committed positions, all eight selected experts at final
layer 39, and gate/up/down projections:

- 96 projection calls and 98,304 output coordinates;
- zero Python-versus-independent-C quantizer mismatches;
- zero Python-versus-independent-C dot mismatches;
- zero Python-versus-captured-backend bit mismatches;
- zero shared-q8 analytical containment failures;
- shared-q8 bound mean `1.6489792925546624e-06`;
- shared-q8 bound maximum `1.6761139491716454e-05`;
- FMA term mean `1.551652039446404e-06`;
- horizontal-reduction term mean `9.732725310825862e-08`;
- raw-x reference bound mean `0.04715500608119396`;
- raw-x reference bound maximum `0.2307644911133298`.

The raw-x term is roughly four orders of magnitude larger and is deliberately
excluded from the target-semantic backend term.

The reused capture remains evidence grade
`empirical_capture_backend_certificate` because its manifest did not record
MXCSR or authenticate the dispatch contract. The derivative ranktrace binary
adds `--enforce-q8-avx2-contract`, forces and records RN-even with FTZ and DAZ
disabled, requires one thread and `GGML_CPU_REPACK=OFF`, and verifies the
floating-point environment after capture. A new capture made with that flag
can make this projection-local arithmetic Grade-C-ready. It does not make the
entire suffix Grade C.

## First known unsupported final-head operation

Routed aggregation and residual-add ordering have captured Grade-D bitwise
checks but do not yet have an analytical Grade-C contract. Assuming those
preceding operations and their F32 arithmetic terms have been bounded, the
first known unsupported final-head operation is
the final RMSNorm square at pinned `ggml/src/ggml-cpu/ops.cpp:3831`:

```cpp
sum += (ggml_float)(x[i00] * x[i00]);
```

The multiplication is binary32 before conversion to `ggml_float` (double).
The current mathematical RMSNorm Lipschitz and coordinate-interval proofs do
not bound the discrepancy introduced by this backend ordering.

A complete suffix contract must additionally cover, in order:

1. every binary32 square;
2. the serial binary64 sum and its ordering;
3. binary64 division by width and conversion to binary32 mean;
4. binary32 `mean + epsilon`;
5. the pinned `sqrtf` result and binary32 reciprocal;
6. the SIMD binary32 scale multiplication;
7. the separate binary32 multiplication by F32 `output_norm.weight`;
8. dynamic Q8_0 quantization of the normalized state;
9. Q8_0 x Q8_0 output-head dot FMA and horizontal reduction.

The verified `output.weight` tensor is Q8_0 with logical shape
`[248320, 2048]`; `output_norm.weight` is F32 with width 2048.

The output quantizer is discontinuous. Reproducing q8 at a nominal centre is
not a sound treatment of an uncertain normalized state. Certification must
either enclose all possible scale/code outcomes, use a conservative
quantization-error enclosure over the complete input region, or exactly
repair the normalized state before quantization.

Until these terms are implemented and tested, any whole-token row must remain
Grade D or fail closed. The build manifest field is intentionally named
`grade_c_projection_arithmetic_ready`; it must never be interpreted as
whole-suffix authorization.

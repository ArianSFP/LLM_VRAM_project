# Backend arithmetic validation

The pinned Python Q8_0 activation quantizer and AVX2/FMA dot reference matched
the independently compiled source-compatible C helper in all tested values.
Across 4 genuine final-layer token
positions, 96 selected-expert
gate/up/down calls, and 98304 output coordinates, the
Python reference had 0 bitwise
mismatches from the captured backend.  The maximum absolute mismatch was
0.0; the maximum ULP mismatch was
0.

The shared-q8 target-semantic bound contained every captured discrepancy
(0 violations).
Its dominant term was
`fma_rounding`.  Exact reconstruction of
the binary16 scale/int8-code activation has zero error, and binary16 scale
products are exact in binary32.  FMA and horizontal-reduction rounding remain
nonzero outward terms.

The much larger `sum_i |W_i| |x_i-q8(x)_i|` term is reported only in the
separate raw-x reference envelope.  It must not be added to a rank shadow
that uses the reconstructed dynamic q8(x), because activation quantization is
then shared target semantics.

Evidence remains `empirical_capture_backend_certificate`.  It is not promoted to grade C:
The calibration manifest does not record MXCSR (rounding mode, FTZ, DAZ) or a runtime-selected kernel identifier. Static source inspection rules out the x86 Q8_0 repack kernel, and captures can validate the reference empirically, but those facts do not authenticate the process floating-point control state for a universal grade-C backend contract.

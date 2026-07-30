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

The conservative per-row bound contained every captured discrepancy
(0 violations).
Activation quantization dominated the bound; binary16 scale products are
exact in binary32, while FMA and horizontal-reduction rounding were retained
as nonzero outward terms.

Evidence remains `empirical_capture_backend_certificate`.  It is not promoted to grade C:
The calibration manifest does not record MXCSR (rounding mode, FTZ, DAZ) or a runtime-selected kernel identifier. Static source inspection rules out the x86 Q8_0 repack kernel, and captures can validate the reference empirically, but those facts do not authenticate the process floating-point control state for a universal grade-C backend contract.

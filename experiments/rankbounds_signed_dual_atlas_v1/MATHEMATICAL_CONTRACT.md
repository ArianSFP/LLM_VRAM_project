# Mathematical Contract

The GGUF/graph precondition audit found:

- `output.bias` is absent;
- `output_norm.weight` is an F32 vector of length 2048;
- RMSNorm epsilon is `9.999999974752427e-7`, hence positive;
- inspected train/validation graph records place one shared RMSNorm and
  `output_norm.weight` multiplication directly before
  `MUL_MAT(output.weight, result_norm)`.

These facts support the proposed common-positive-denominator cancellation in
the continuous model, but the required controlled tests and genuine arithmetic
agreement audit were not run because Stage 0 became blocked. The verdict is
therefore **BLOCKED**, not VALID.

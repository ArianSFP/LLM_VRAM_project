# Partial replay failure report

Verdict: fail-closed pre-Gate-A operation-audit diagnostic; no scientific
replay result.

The run passed the corrected exact K/V cache checks. It stopped at ordinal
3720 because the supposed exact-input SOFT_MAX audit also recomputed the
preceding Q dot K contraction under the continuous float64 contract. Its
maximum probability error was `2.84238523e-4`, exceeding the frozen `2e-5`
operation sentinel.

An independent authenticated diagnostic then began at the actual captured
SOFT_MAX operand (ordinal 3719), applied the exact mask and scale `0.0625`, and
matched ordinal 3720 with maximum errors `5.65150324e-8` in float64 and
`8.94069672e-8` in float32. The operation and QK-accumulation audits must be
separated; no tolerance is widened.

No replay output directory was published, and this run contributes no Gate-A,
VJP, K=2, or certificate evidence.

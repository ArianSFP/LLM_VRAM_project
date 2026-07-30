# Build blocker

Stage `final-moe` is first blocked by the absent analytical contract for
routed F32 aggregation and residual additions. The first known unsupported
final-head operation is the final RMSNorm binary32 square before double
accumulation.

Level 4 was not opened because the preceding whole-token Level 3 contract is blocked. Projection-local Q8 bounds do not cover the pinned final RMSNorm and uncertain-state Q8 output head.

Resume only after `provenance/final_head_backend_gap.json` is replaced by a tested analytical contract covering the complete final suffix.

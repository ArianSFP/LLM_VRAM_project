# Build blocker

Stage `suffix-depth` is first blocked by the absent analytical contract for
routed F32 aggregation and residual additions. The first known unsupported
final-head operation is the final RMSNorm binary32 square before double
accumulation.

The progressive stop rule forbids deeper suffix propagation before a useful and sound final-down whole-token certificate exists. Attention, normalization, routing, and state operations at deeper boundaries are therefore not silently replaced by nominal VJPs.

Resume only after `provenance/final_head_backend_gap.json` is replaced by a tested analytical contract covering the complete final suffix.

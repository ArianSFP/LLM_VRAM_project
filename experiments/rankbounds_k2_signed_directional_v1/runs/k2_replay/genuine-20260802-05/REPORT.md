# Partial replay failure report

Verdict: fail-closed pre-Gate-A route-semantics diagnostic; no scientific
replay result.

The run passed the authenticated capture, exact cache-layout, and isolated
softmax-operation checks. It stopped at ordinal 3736 because the continuous
float64 router ranked experts 9 and 248 in the opposite order from the captured
float32 backend. Both paths selected exactly the same eight-expert set.

An independent read-only capture audit confirmed that the captured order is
genuinely descending: expert 248 exceeds expert 9 by `0.004357337951660156` in
captured logits, while the eighth-to-ninth membership gap is
`0.3426055908203125`. The failed implementation incorrectly treated an internal
expert-axis permutation as a fixed-route membership change. Downstream fixed-
route replay must preserve the authenticated expert order while failing closed
on any actual selected-set change. This semantic correction does not authorize
scientific use and does not weaken the later router-stability requirement.

No replay output directory was published, and this run contributes no Gate-A,
VJP, K=2, or certificate evidence.

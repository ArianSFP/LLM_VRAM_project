# Partial replay failure report

Verdict: fail-closed pre-Gate-A implementation diagnostic; no scientific
replay result.

The exact attention-operation audit found that the decoded post-update value
cache did not contain the captured current V at the authenticated write index.
The follow-up byte audit identified the cause: ordinal 3713 has GGML strides
`[2,262144,1024,524288]`, so its axes are `[token,head,width]`, unlike the key
view's `[width,head,token]`. Applying the key transpose to V produced 510/512
mismatches; the value-specific transpose was byte exact for all 512 values.

No replay output directory was published, and this run contributes no Gate-A,
VJP, K=2, or certificate evidence.

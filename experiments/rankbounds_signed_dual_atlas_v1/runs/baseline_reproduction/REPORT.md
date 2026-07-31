# Stage-0 baseline reproduction

The required PR #3 baseline reproduced exactly and the Stage-0 gate passed.
This run read only an explicit, hash-pinned evidence allow-list. It did not
open a new-method test shard manifest, tensor, target, or logit payload.

## Corpus and scope

- 16 independent sequences and 128 teacher-forced positions.
- Whole-sequence split: train 8/64, validation 4/32, test 4/32.
- Approximation scope: `final_selected_expert_down_only`.
- Earlier layers, final-layer input, route/selected experts, routing weights,
  gate/up, materialized SwiGLU/down inputs, the shared expert, and other
  residual branches were held fixed.

## Independently recomputed validation facts

- Rank-64 median `G_cs`: `28.2319833632345`.
- Rank-64 median `G_cancel`: `2.20001493833449`.
- Rank-64 median `G_total`: `61.6054070207694`.
- Global Cauchy: 11/64 pairs and 3/32 tokens.
- Exact absolute expert scalar oracle: 63/64 pairs and 31/32 tokens.
- Exact signed expert aggregation oracle: 63/64 pairs and 31/32 tokens.
- Standard-coordinate width-one oracle: 33/64 pairs and 14/32 tokens.
- Shared affine core: 0/64 pairs and 0/32 tokens for all six configurations.
- Mathematical containment checks: 38,848; failures: 0.
- Repair reproduction checks: 16; failures: 0.
- Existing Grade-C certificate rows: 0.

The oracle and geometry results are Grade B diagnostics, not deployable token
certificates. New-method test data remains closed.

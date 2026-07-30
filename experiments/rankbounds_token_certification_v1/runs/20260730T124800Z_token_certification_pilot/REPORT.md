# Run report

Run: `20260730T124800Z_token_certification_pilot`

## Evidence availability

One or more measurement tables contain rows. Each row retains its full configuration and evidence-grade identity.

Empty tables and blank fields are treated as unavailable evidence, never as measured zeros.

## Primary metrics

- Candidate agreement by rank: 16 explicitly reported configuration row(s); no cross-configuration pooling
- Rigorous certification by rank: unavailable — source table has no measurement rows
- Empirical-backend certificate results by rank: unavailable — source table has no measurement rows
- Run-scope false certificate count: unavailable — requires exactly one passing run-scope false_token_certificate audit row
- First-certification rank (evidence grade shown): unavailable — source table has no measurement rows
- Certificate slack (evidence grade shown): unavailable — source table has no measurement rows
- CPU repair relay: unavailable — source table has no measurement rows

## Required table inventory

| Table | Rows | Availability |
|---|---:|---|
| trace_coverage.csv | 128 | available |
| backend_equivalence.csv | 101 | available |
| candidate_agreement.csv | 16 | available |
| exact_margin_distribution.csv | 14 | available |
| shadow_margin_distribution.csv | 14 | available |
| token_certification_by_rank.csv | 0 | unavailable |
| conditional_certification.csv | 0 | unavailable |
| unconditional_certification.csv | 0 | unavailable |
| first_certification_rank.csv | 0 | unavailable |
| certificate_slack.csv | 0 | unavailable |
| bound_tightness.csv | 0 | unavailable |
| nominal_oracle_vs_rigorous.csv | 448 | available |
| error_budget.csv | 0 | unavailable |
| vocabulary_competitors.csv | 0 | unavailable |
| vocabulary_tail.csv | 0 | unavailable |
| router_certification.csv | 0 | unavailable |
| suffix_depth_results.csv | 0 | unavailable |
| approximation_scope_results.csv | 0 | unavailable |
| basis_comparison.csv | 0 | unavailable |
| coefficient_precision.csv | 0 | unavailable |
| rank_gain_per_byte.csv | 0 | unavailable |
| exact_repair_actions.csv | 0 | unavailable |
| oracle_action_regret.csv | 0 | unavailable |
| cpu_repair_relay.csv | 0 | unavailable |
| speculative_depth.csv | 0 | unavailable |
| domain_generalisation.csv | 56 | available |
| margin_deciles.csv | 280 | available |
| hard_tokens.csv | 56 | available |
| hard_layers.csv | 0 | unavailable |
| hard_routes.csv | 0 | unavailable |
| resource_usage.csv | 16 | available |
| nvme_io.csv | 16 | available |
| memory_footprint.csv | 16 | available |
| soundness_audit.csv | 0 | unavailable |
| failure_reproductions.csv | 0 | unavailable |
| confidence_intervals.csv | 142 | available |

## Interpretation guardrails

- Evidence grades A and B are not mathematical certificates.
- A certificate requires strict positive slack and full-vocabulary coverage.
- Token certification does not certify hidden, recurrent, or KV state.
- Timing belongs to the low-memory NVMe experiment and is not production throughput.


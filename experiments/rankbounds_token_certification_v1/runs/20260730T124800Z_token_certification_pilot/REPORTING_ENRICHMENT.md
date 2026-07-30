# Reporting enrichment

This is a reporting-only enrichment. It opened no raw tensor or logit payload and issued no certificate.

## Canonical tables

| Table | Status | Rows | Reason |
|---|---:|---:|---|
| `approximation_scope_results.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `basis_comparison.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `bound_tightness.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `certificate_slack.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `coefficient_precision.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `conditional_certification.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `confidence_intervals.csv` | enriched_grade_a_descriptive | 142 | whole-sequence clustered intervals for empirical top-K containment |
| `cpu_repair_relay.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `error_budget.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `exact_repair_actions.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `first_certification_rank.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `hard_layers.csv` | left_header_only | 0 | only final layer 39 was evaluated nominally; no sound cross-layer ambiguity attribution exists |
| `hard_routes.csv` | left_header_only | 0 | the evaluated scope held the authoritative exact route fixed; router uncertainty was not evaluated |
| `hard_tokens.csv` | populated_grade_a_descriptive | 56 | empirically wrong shadow candidates plus the lowest exact-margin equal-count decile; no ambiguity, slack, repair, or certificate claim |
| `margin_deciles.csv` | populated_grade_a_descriptive | 280 | exact and shadow margin equal-count deciles; all certificate fields deliberately blank |
| `nominal_oracle_vs_rigorous.csv` | preexisting_grade_b_rows_preserved | 448 | corrected-definition nominal diagnostics were already assembled; rigorous comparison fields remain blank |
| `oracle_action_regret.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `rank_gain_per_byte.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `router_certification.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `speculative_depth.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `suffix_depth_results.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `token_certification_by_rank.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `unconditional_certification.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `vocabulary_competitors.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |
| `vocabulary_tail.csv` | left_header_only | 0 | left header-only: the canonical schema classifies this as a certificate table and rejects evidence grades A/B |

## Evidence contract

- Grade A supplies descriptive candidate/margin/top-K observations only.
- Grade B supplies a continuous-float64 nominal VJP screen only.
- No Grade C row exists; rigorous certification metrics are unavailable, not zero.
- Exact routes were held fixed in the evaluated scope, so router certification is unavailable.
- All bootstrap intervals resample whole sequence IDs; four sequences per held-out split make them screening-level.

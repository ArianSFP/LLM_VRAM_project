# Retained-output instrumentation equivalence

- Status: **pass**
- Scientific use authorized: **true**
- Committed tokens match: true
- Greedy tokens match: true
- Comparisons: 15
- Replay input capture: blocked; retention does not supply callback-invisible inputs.

| Comparison | Role | Exact fraction | Abs max | Rel max | ULP max | Pass |
|---|---|---:|---:|---:|---:|---|
| disabled_retained_vs_enabled_retained | layer38_recurrent_state_before | 1.000000000 | 0 | 0 | 0 | true |
| enabled_retained_vs_enabled_cb_eval | layer38_recurrent_state_before | 1.000000000 | 0 | 0 | 0 | true |
| disabled_retained_vs_enabled_retained | layer38_recurrent_state_after | 1.000000000 | 0 | 0 | 0 | true |
| enabled_retained_vs_enabled_cb_eval | layer38_recurrent_state_after | 1.000000000 | 0 | 0 | 0 | true |
| disabled_retained_vs_enabled_retained | layer38_routed_aggregate | 1.000000000 | 0 | 0 | 0 | true |
| enabled_retained_vs_enabled_cb_eval | layer38_routed_aggregate | 1.000000000 | 0 | 0 | 0 | true |
| disabled_retained_vs_enabled_retained | layer39_routed_aggregate | 1.000000000 | 0 | 0 | 0 | true |
| enabled_retained_vs_enabled_cb_eval | layer39_routed_aggregate | 1.000000000 | 0 | 0 | 0 | true |
| disabled_retained_vs_enabled_retained | final_hidden_state | 1.000000000 | 0 | 0 | 0 | true |
| enabled_retained_vs_enabled_cb_eval | final_hidden_state | 1.000000000 | 0 | 0 | 0 | true |
| disabled_retained_vs_enabled_retained | final_logits | 1.000000000 | 0 | 0 | 0 | true |
| enabled_retained_vs_enabled_cb_eval | final_logits | 1.000000000 | 0 | 0 | 0 | true |
| disabled_direct_vs_enabled_direct | final_logits | 1.000000000 | 0 | 0 | 0 | true |
| disabled_direct_vs_disabled_retained | final_logits | 1.000000000 | 0 | 0 | 0 | true |
| enabled_direct_vs_enabled_retained | final_logits | 1.000000000 | 0 | 0 | 0 | true |

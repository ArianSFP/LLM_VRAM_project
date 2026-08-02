# Status

- run_id: `retained-20260802-01`
- state: instrumentation_equivalence_pass
- evidence: genuine one-token paired callback-disabled/enabled smoke
- callback_disabled_exit_code: 0
- callback_enabled_exit_code: 0
- retained_equivalence: pass
- exact_comparisons: 15/15
- maximum_absolute_error: 0
- maximum_relative_error: 0
- maximum_ulp: 0
- callback_disabled_root_dropped_records: 0
- callback_disabled_retained_dropped_records: 0
- callback_enabled_root_dropped_records: 0
- callback_enabled_retained_dropped_records: 0
- committed_token_ids_match: true
- greedy_token_ids_match: true
- scientific_instrumentation_use_authorized: true
- replay_readiness: blocked_callback_invisible_inputs_not_supplied_by_retention
- used_for_timing: false
- heldout_opened: false

The disabled arm used `cb_eval = null`. The six independently retained
post-graph boundaries matched the enabled arm bit-for-bit, and the enabled
retained boundaries matched the enabled `cb_eval` copies bit-for-bit. Direct
full logits and token identities also matched.

This PASS covers instrumentation equivalence only. The smoke trace remains
unusable for offline suffix replay until genuine callback-invisible RoPE,
`SET_ROWS`, attention-mask, and context-length inputs are captured and
authenticated. No replay, VJP, Grade-B1 result, certificate, or held-out
statistic is claimed by this run.

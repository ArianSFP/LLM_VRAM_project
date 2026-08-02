# Status

- state: FAILED_CLOSED_AT_SEQUENCE_SENSITIVE_ROUTER_ORDER_AUDIT
- failure_ordinal: 3736
- captured_route: `[250, 248, 9, 246, 1, 92, 75, 241]`
- replay_route: `[250, 9, 248, 246, 1, 92, 75, 241]`
- selected_set_changed: false
- captured_248_minus_9_logit: 0.004357337951660156
- captured_eighth_minus_ninth_logit: 0.3426055908203125
- tmux_exit_code: 1
- measured_real_seconds: 36.29
- scientific_result: false
- scientific_use_authorized: false
- gate_a_replay_agreement_passed: false
- replay_output_created: false
- heldout_opened: false

The implementation stopped conservatively before publishing output. The
follow-up correction distinguishes exact fixed-route set membership from the
permutation of the aligned expert axis; any real membership change remains a
hard failure.

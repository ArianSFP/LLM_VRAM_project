# Status

- state: FAILED_CLOSED_AT_CONFLATED_QK_SOFTMAX_AUDIT
- failure_ordinal: 3720
- observed_absolute_error_max: 0.000284238523
- frozen_sentinel: 0.00002
- tmux_exit_code: 1
- measured_real_seconds: 38.38
- scientific_result: false
- scientific_use_authorized: false
- gate_a_replay_agreement_passed: false
- replay_output_created: false
- heldout_opened: false

The run passed the exact K/V-cache row audit, then rejected an operation check
that recomputed Q dot K in float64 before applying softmax. A follow-up audit
starting at captured ordinal 3719 isolates the SOFT_MAX operation and passes by
more than two orders of magnitude.

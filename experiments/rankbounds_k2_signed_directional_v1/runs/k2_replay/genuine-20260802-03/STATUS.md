# Status

- state: FAILED_CLOSED_DURING_EXACT_ATTENTION_OPERATION_AUDIT
- failure_boundary: layer-39 post-update value cache
- tmux_exit_code: 1
- measured_real_seconds: 55.12
- scientific_result: false
- scientific_use_authorized: false
- gate_a_replay_agreement_passed: false
- replay_output_created: false
- heldout_opened: false

The partial diagnostic rejected the generic K/V-cache axis decoder before
writing an output tree. The authenticated key and value views have equal
logical shapes but different byte strides and therefore different axis roles.
The independent layout diagnostic proves the value-specific mapping exactly.

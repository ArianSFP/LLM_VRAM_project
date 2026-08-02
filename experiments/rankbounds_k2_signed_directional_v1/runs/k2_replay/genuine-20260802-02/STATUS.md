# Status

- state: FAILED_CLOSED_DURING_REPLAY
- failure_role: `l38_beta`
- tmux_exit_code: 1
- measured_real_seconds: 20.67
- scientific_result: false
- scientific_use_authorized: false
- replay_output_created: false
- heldout_opened: false

The authenticated replay rejected captured GGML shape `[1,32,1,1]` at the
layer-38 beta vector decoder. No scientific result directory was emitted.
Independent review also blocked relaunch until the per-head layer-39 Q/gate
layout, continuous router weights, and numeric authorization gate were fixed.

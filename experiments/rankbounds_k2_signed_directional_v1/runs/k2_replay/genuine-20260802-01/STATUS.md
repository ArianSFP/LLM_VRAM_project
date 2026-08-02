# Status

- state: FAILED_BEFORE_REPLAY
- tmux_exit_code: 127
- scientific_result: false
- scientific_use_authorized: false
- replay_output_created: false
- heldout_opened: false

The immutable runner stopped before Python started because `/usr/bin/time` is
not installed in the Pod image. No model operation or replay result was
produced. The runner was not modified or reused; the next attempt used a new
run ID.

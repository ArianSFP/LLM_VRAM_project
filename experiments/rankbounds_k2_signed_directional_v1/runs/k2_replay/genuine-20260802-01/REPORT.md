# Replay launch report

Verdict: non-scientific launcher failure.

The named tmux session exited with code 127 before invoking the replay because
the container lacks `/usr/bin/time`. No output directory was created by the
replay implementation, and this run contributes no replay, VJP, or certificate
evidence.

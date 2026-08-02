# Genuine replay failure report

Verdict: fail-closed implementation diagnostic; no scientific replay result.

The capture and model identities were supplied to the genuine replay. The run
stopped at `l38_beta` because the strict decoder did not yet accept the
authenticated vector layout `[1,32,1,1]`. The traceback is preserved in
`logs/genuine-replay-20260802-02.log`. The run emitted no scientific output and
does not contribute replay, VJP, or certificate evidence.

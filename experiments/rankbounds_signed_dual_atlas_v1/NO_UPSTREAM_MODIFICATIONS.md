# Upstream Modification Audit

Result: **FAILED**

`SOURCE_DIR` remained unchanged over the captured interval. `TRACE_SOURCE_DIR`
did not: three generated Python bytecode files appeared after the before
snapshot.

The files have not been deleted, moved, renamed, rewritten, or otherwise
altered after detection because the task forbids modifying the source
experiment. Exact paths and hashes are in
`provenance/isolation_failure.json`.

The authoritative GGUF was read only and its SHA-256 matched the expected
digest.

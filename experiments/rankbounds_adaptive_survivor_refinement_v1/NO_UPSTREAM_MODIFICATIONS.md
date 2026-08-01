# No upstream modifications

The candidate-major source experiment, survivor source experiment, signed-dual
experiment, trace experiment, authoritative GGUF, and folded output matrix are
immutable inputs. All generated files belong below this experiment directory.

Before/after SHA-256 manifests and the final Git path audit are authoritative.
The final isolation comparison passed: all five protected manifest pairs have
identical path/size/SHA records, the nine inaccessible pytest/tool-cache paths
are unchanged, no tracked path outside WORK_DIR changed, and the sole
pre-existing unrelated untracked root remains unchanged.

The exhaustive `before` traversal began at
`2026-08-01T12:42:39.4089441+01:00` and writes its JSON atomically only after
the traversal completes. Its timing limitation is disclosed in
`provenance/provenance_capture_timing.json`; the final claim depends on exact
before/after content equality and Git path isolation, not on treating the JSON
completion time as earlier than all WORK-local setup.

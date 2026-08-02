# Remote-only artifacts

No artifact is currently remote-only. The authenticated 21.1 MB callback
tensor payload, final logits, metadata, replay sidecars, retained-reference
mirror, compact replay artifacts through `genuine-20260802-07`, and both
pre-Gate-A VJP diagnostic bundles are present locally. The initial transfer
omitted the two retained-reference files. They
were restored only by concatenating the six byte-identical authenticated
callback slices in the pinned shared-writer order and rebasing their serialized
offsets. Both restored whole-file byte counts and SHA-256 values exactly match
the immutable capture manifest; the recovery is recorded in
`provenance/retained_reference_recovery.json`.

The local `genuine-20260802-07` diagnostic subsequently authenticated the
complete manifest and read the authoritative GGUF successfully. Persistent
mirrors of the trace and the 36.9 GB GGUF remain on network volume
`cywrify8o4` at `/workspace`; the authoritative GGUF also exists locally, so
the remote model does not need to be downloaded again.

The volume was independently verified as a present 600 GB STANDARD volume in
`EU-RO-1`. It has not been deleted or resized. Fallback Pod `ybg590yz3srvx5`
was stopped after compact-result retrieval, so GPU billing is inactive; the
persistent volume and its ongoing storage billing are intentionally retained.

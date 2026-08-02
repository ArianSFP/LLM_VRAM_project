# No upstream modifications

This experiment treats these directories as immutable inputs:

- `experiments/rankbounds_nvme_sealing_v1`
- `rankbounds_codex_pack_real_qwen_v2`

The experiment records recursive per-file SHA-256 manifests and deterministic
tree digests before and after execution. It does not use symlinks or junctions,
and all generated files are confined to
`experiments/rankbounds_token_certification_v1`.

Pre-existing untracked files inside the upstream directories are part of the
immutable baseline; their presence is not attributed to this experiment.


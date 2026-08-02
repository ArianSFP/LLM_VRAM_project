# No upstream modifications

The following paths are immutable scientific inputs:

- `experiments/rankbounds_multilayer_dynamic_adjoint_v1`
- `experiments/rankbounds_adaptive_survivor_refinement_v1`
- `experiments/rankbounds_token_certification_v1`
- `Qwen3.6-35B-A3B-Q8_0.gguf`

All reused files were opened read-only. The before/after tracked status,
declared-input hashes, model hash, trace-corpus aggregate, and directory
inventories are captured under `provenance/`. Completion comparison
`provenance/isolation_comparison.json` passed with zero failures and zero
warnings, and reports no committed path outside this work directory.
Pre-existing untracked `experiments/rankbounds_nvme_sealing_v1/` and `infra/`
were recorded and preserved, not treated as experiment outputs.

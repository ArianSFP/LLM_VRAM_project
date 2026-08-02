# No upstream modifications

The following paths are immutable scientific inputs:

- `experiments/rankbounds_multilayer_dynamic_adjoint_v1`
- `experiments/rankbounds_adaptive_survivor_refinement_v1`
- `experiments/rankbounds_token_certification_v1`
- `Qwen3.6-35B-A3B-Q8_0.gguf`

All reused files are opened read-only. Before/after tracked status, declared-input hashes, and aggregate directory inventories are captured under `provenance/`. Any changed tracked or declared scientific input outside this work directory is blocking. Pre-existing untracked `experiments/rankbounds_nvme_sealing_v1/` and `infra/` are recorded and preserved, not treated as experiment outputs.

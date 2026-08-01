# No upstream modifications policy

The following inputs are immutable for this experiment:

- `experiments/rankbounds_survivor_signed_certificate_v1`
- `experiments/rankbounds_signed_dual_atlas_v1`
- `experiments/rankbounds_token_certification_v1`
- `experiments/rankbounds_folded_mips_certificate_v1/databases/genuine_factor_validation/G_folded.f64`
- `Qwen3.6-35B-A3B-Q8_0.gguf`

They may be opened only read-only. The complete GGUF must not be duplicated. Source experiment files must not be edited, regenerated, reformatted, renamed, or hydrated. Authenticated source modules may be imported for read-only algorithms and format readers, but every generated record and cache must be written below WORK_DIR; no source import is a mutable runtime dependency.

All new code, virtual environments, temporary files, databases, tables, plots, checkpoints, logs, and reports belong beneath `experiments/rankbounds_candidate_major_direct_pair_v1`.

Before manifests are stored in `provenance/*_before.json`. Completion requires new `*_after.json` manifests and a fail-closed comparison of path, byte count, and SHA-256 for every readable file outside WORK_DIR. Any unexpected difference blocks the experiment.

The repository enumeration intentionally excludes `.git/` bookkeeping and WORK_DIR itself. It covers every other readable repository file, including the authoritative GGUF, folded output matrix, trace corpus, and all three declared source experiments. The final checkpoint separately requires the pinned source ref, the experiment branch name, no tracked or committed path outside WORK_DIR, and no new untracked path outside WORK_DIR. The pre-existing untracked `experiments/rankbounds_nvme_sealing_v1/` entry is user-owned and is accepted only when its status entry and readable content are unchanged from the before checkpoint.

Transient outside-WORK_DIR writes are listed in `provenance/integrity_incidents.json`. Every incident must identify a repository-relative path, be marked removed, be absent at final verification, and still be covered by equality of the before/after repository manifests. An incident ledger never substitutes for content equality.

## Final attestation

The completion manifests and fail-closed isolation comparison were produced on
2026-08-01. All four before/after comparisons passed: SOURCE_DIR,
DUAL_SOURCE_DIR, TRACE_SOURCE_DIR, and the repository outside WORK_DIR are
byte-for-byte and hash-for-hash unchanged for every readable file. The set of
approved inaccessible cache paths was unchanged. The one recorded transient
`v/cache/nodeids` incident was removed, was absent at verification, and had no
scientific impact. No tracked or committed path outside WORK_DIR changed.

Authoritative result: `provenance/isolation_comparison.json` has
`status: pass`, `passed: true`, and `final_verification: true`.

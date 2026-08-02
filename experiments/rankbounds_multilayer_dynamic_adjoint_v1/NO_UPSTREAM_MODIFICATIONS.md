# Upstream modification audit

The scientific inputs remained unchanged. Final before/after checks passed for:

- `rankbounds_adaptive_survivor_refinement_v1` (327 tracked files);
- `rankbounds_candidate_major_direct_pair_v1` (480 tracked files);
- `rankbounds_token_certification_v1` (726 tracked files);
- the authoritative GGUF, whose complete SHA-256 remained
  `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`.

No tracked file outside this experiment changed. The repository-wide status
attestation is nevertheless **blocked** because an untracked `infra/` tree
appeared after the before snapshot. It is not attributed to this experiment,
was preserved as potentially user-owned concurrent work, and is excluded from
staging and publication. The pre-existing untracked
`experiments/rankbounds_nvme_sealing_v1/` entry was unchanged.

Authoritative records:

- `provenance/source_before.json` / `source_after.json`
- `provenance/direct_pair_source_before.json` / `direct_pair_source_after.json`
- `provenance/trace_source_before.json` / `trace_source_after.json`
- `provenance/repository_outside_before.json` / `repository_outside_after.json`
- `provenance/isolation_comparison.json`
- `provenance/integrity_incidents.json`

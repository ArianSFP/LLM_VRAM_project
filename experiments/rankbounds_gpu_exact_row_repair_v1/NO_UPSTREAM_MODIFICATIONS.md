# Upstream modification audit

## Protected scientific inputs: PASS

The final before/after comparison confirms that this experiment did not modify
any of the four declared immutable source trees:

- `experiments/rankbounds_k2_signed_directional_v1`
- `experiments/rankbounds_multilayer_dynamic_adjoint_v1`
- `experiments/rankbounds_candidate_major_direct_pair_v1`
- `rankbounds_codex_pack_real_qwen_v2`

Their tracked-file tree hashes are identical before and after. The local GGUF,
the copy on the restored Runpod, and every authenticated trace file also pass
their repeated byte-count/SHA-256 checks. The authoritative GGUF was opened
read-only and was neither copied nor modified by the experiment.

## Whole repository outside WORK_DIR: FAIL CLOSED

The broader tracked-repository comparison is **FAIL**. During this experiment,
a concurrent sibling task added and changed tracked files below:

```text
experiments/rankbounds_k2_gate_a_authorized_v1
```

All paths reported by the comparison are confined to that sibling experiment;
none belongs to this WORK_DIR or the four protected source trees. This
experiment did not create those sibling changes, but the user requirement says
that any unexpected tracked modification outside WORK_DIR is blocking.
Accordingly, the repository-wide isolation gate is recorded as
`BLOCKING_FAILURE_CONCURRENT_SIBLING_ACTIVITY`, not silently passed.

The authoritative evidence is in `provenance/isolation_comparison.json` and
the five `*_before.json` / `*_after.json` snapshot pairs. This distinction is
important: declared source/scientific immutability is established, while a
claim that the *entire repository* stayed unchanged is not.

## Recorded non-source incident

The first native helper build also wrote 24 cache-miss objects to a pre-existing
user ccache directory outside WORK_DIR. It did not change source, model, trace,
manifest, or tracked repository files. The build was reconfigured with ccache
disabled and rebuilt cleanly below WORK_DIR. The incident remains recorded in
`provenance/integrity_incidents.json`.

# Status

- state: `pre_gate_a_vjp_diagnostic_complete_science_blocked`
- source_parent_commit:
  `f957a5f78faa1cf66cfbec487daf4590e0b1956b`
- source_experiment_head:
  `39206f5afaf96474f6edb5bbb7c2bc831c4e88ac`
- new_experiment_branch: `agent/rankbounds-k2-signed-directional-v1`
- new_experiment_head: `ae5a9b045c56b1c15688aa7bb64c6414aa2582fa`
- completion_integrity_snapshots: pass; zero failures and zero warnings
- primary_verdict: `SCIENTIFICALLY BLOCKED`
- heldout_opened: false

## Authoritative model

- source: `unsloth/Qwen3.6-35B-A3B-GGUF`
- source_revision: `10fcfcad3b0e6a9f34c382b1fe98195762dd1186`
- file_bytes: 36,903,140,320
- model_sha256:
  `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`
- local_and_remote_sha256_status: pass

## Trace and instrumentation

- instrumentation_equivalence: pass
- exact_retained_callback_direct_comparisons: 15/15
- maximum_absolute_error: 0
- maximum_relative_error: 0
- maximum_ulp: 0
- dropped_records: 0
- callback_instrumentation_scientific_use_authorized: true
- genuine_capture_run_id: `replay-inputs-20260802-01`
- manifest_sha256:
  `915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee`
- callback_tensor_records: 174
- callback_tensor_payload_bytes: 21,111,260
- callback_invisible_replay_input_records: 5
- callback_invisible_replay_input_bytes: 5,152
- genuine_one_token_replay_input_complete_trace: pass

The initially omitted retained-reference files were recovered solely by
concatenating six byte-identical authenticated callback slices under the
pinned writer serialization contract. No scientific value was synthesized.
The recovered 5,212,160-byte `tensors.bin` has SHA-256
`77a5e48c8a468381979c1c6ea89b70adf0ea25f45c2524355e75e71c18603f36`;
the recovered 6,480-byte `tensors.jsonl` has SHA-256
`ade44b1957dbc8425edc9ae36db4d499ba4aef49192fd88938b6cd48d65a462d`.
Both exactly match the immutable capture manifest.

## Replay status

- current_replay_run: `genuine-20260802-07`
- execution_host: local Windows x64
- runpod_used: false
- used_for_timing: false
- observed_wall_seconds_including_launcher_and_model_reverification: 98
- input_authentication_passed: true
- model_reverified_after_replay: true
- gross_semantic_sentinels: 67/67 pass
- requested_output_rows: 8/248,320
- complete_final_logits_replayed: false
- gate_a_threshold_selected: false
- gate_a_replay_agreement_passed: false
- scientific_use_authorized: false
- evidence_grade: `not_applicable_pre_gate_a_semantic_diagnostic`

The largest observed normalized RMS error was `0.00913618` at ordinal 3698
(`l39_query_pre_rope`). The largest observed relative L2 error was
`0.0147876` at ordinal 3728 (`l39_attention_output`). The worst gross
maximum-absolute sentinel deviation was `0.563926076` at ordinal 3719
(`l39_attention_scores`). These are empirical diagnostics under different
continuous-float64 and empirical-backend arithmetic contracts, not Gate-A
thresholds or universal arithmetic bounds.

Both selected route sets match. Layer 38 also matches route order. Layer 39
does not: the captured order is `[250, 248, 9, 246, 1, 92, 75, 241]`, while
the continuous replay ranks `[250, 9, 248, 246, 1, 92, 75, 241]`. Nominal set
agreement is not a router-stability certificate.

## Validation

- local_suite: 294 passed, 2 skipped, 0 failed, 0 errors in 51.34 seconds
- remote_controlled_autograd: 1 passed, 0 failed, 0 warnings in 3.15 seconds
- remote_torch: `2.8.0+cu128`
- remote_cuda_runtime: `12.8`
- remote_cuda_visible_devices: empty

The remote test independently validates the manual suffix VJP against PyTorch
float64 autograd on a deterministic controlled fixture. It ran on the remote
CPU because `CUDA_VISIBLE_DEVICES` was empty. It used no genuine captured
activation and does not authorize Gate A, a genuine VJP, or scientific use.
The other local skip is a Windows account inability to create the symlink test
fixture; the fail-closed symlink/reparse rejection remains implemented.

## Sealed suffix-VJP diagnostic

- run_id: `genuine-pre-gate-a-20260802-02`
- execution_host: approved RunPod fallback
- implementation_head: `ae5a9b045c56b1c15688aa7bb64c6414aa2582fa`
- candidate/competitor: 11 / 1528
- nominal_margin: 2.0349301567681906
- finite_difference_step_records: 12
- suffix_coordinate_max_relative_error: 5.019861901622943e-09
- suffix_directional_max_relative_error: 9.699879591217868e-10
- layer38_moe_coordinate_max_relative_error: 4.9778806695587535e-11
- layer38_moe_directional_max_relative_error: 3.7767655260951807e-10
- thresholds_enabled: false
- audit_pass_decision: unavailable/null
- gate_a_replay_agreement_passed: false
- scientific_use_authorized: false

The sealed factory and numerical audit completed, but this remains a
pre-Gate-A implementation diagnostic. The cache-forward alignment artifact is
absent, so it is not a Grade-B scientific VJP result.

## Scientific gates and verdicts

- TWO-LAYER TRACE: `COMPLETE` for the authenticated one-token smoke trace
- GATE-A OFFLINE REPLAY: `BLOCKED`
- K2 EXACT-ACTIVATION DOWN GEOMETRY: `BLOCKED`
- PROJECTION-ASYMMETRIC FINAL-MoE: `BLOCKED`
- SIGNED DIRECTIONAL SWIGLU: `BLOCKED`
- DYNAMIC-ADJOINT BASIS: `BLOCKED`
- K2 FIXED-ROUTE CERTIFICATE: `BLOCKED`
- K2 ROUTER STABILITY: `BLOCKED`
- DATABASE SCALABILITY: `BLOCKED`
- PRIMARY VERDICT: `SCIENTIFICALLY BLOCKED`

No scientifically authorized, thresholded Grade-B VJP pass, K=2 oracle
statistic, proof-byte ratio, asymmetric-precision result, signed-SwiGLU
result, dynamic-adjoint result, fixed-route certificate, route certificate,
complete-vocabulary certificate, containment-failure count,
false-certificate count, or held-out statistic is available. The completed
one-token VJP audit remains an explicitly pre-Gate-A diagnostic. None of the
unavailable scientific quantities is reported as numeric zero.

The start and completion integrity snapshots passed. The final comparison has
zero failures, zero warnings, unchanged declared scientific-input aggregates,
the expected model SHA-256, and no committed path outside WORK_DIR.

## RunPod final state

Approved fallback Pod `ybg590yz3srvx5` used one NVIDIA RTX PRO 6000 Blackwell
Server Edition GPU, 96 GB nominal VRAM, and an approved price of $1.99/hour. It used image
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, a 30 GB container disk, and
the existing 600 GB STANDARD network volume `cywrify8o4` mounted at
`/workspace`. The official control plane now reports the Pod `EXITED`, so GPU
billing is inactive. The Pod and network volume are retained; ongoing storage
billing remains. The latest Pod-cost query was explicitly incomplete because
its final partial-hour bucket had not yet been ingested.

Any run expected to exceed two hours requires separate explicit approval.

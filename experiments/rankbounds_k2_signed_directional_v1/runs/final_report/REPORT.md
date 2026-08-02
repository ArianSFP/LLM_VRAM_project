# K=2 signed-directional experiment report

Status: **SCIENTIFICALLY BLOCKED AT GATE A**.

The experiment has captured and authenticated a genuine replay-input-complete
one-token layer-38-to-39 trace. Callback instrumentation is exactly equivalent
to the callback-disabled execution. A continuous dequantized-Q8 float64 suffix
implementation completed a partial-output-head semantic diagnostic, but no
scale-aware Gate-A replay threshold was selected and scientific replay use is
disabled. A sealed authenticated suffix-VJP diagnostic subsequently completed
12 finite-difference step records with thresholds disabled and no pass
decision. Consequently, no Grade-B VJP, K=2 oracle, certificate, or held-out
statistic is claimed.

## Provenance

- `source_parent_commit`:
  `f957a5f78faa1cf66cfbec487daf4590e0b1956b`
- `source_experiment_head`:
  `39206f5afaf96474f6edb5bbb7c2bc831c4e88ac`
- `new_experiment_head` (tested implementation freeze and sealed execution):
  `ae5a9b045c56b1c15688aa7bb64c6414aa2582fa`

The source experiment is exactly one commit ahead of the parent scientific
checkpoint, with the parent as merge base. This is the expected parent-child
relationship, not an integrity failure. No commit was reset, rewritten, or
force-updated.

The start-of-experiment and completion integrity snapshots passed. Required
`source_after`, `final_down_source_after`, `trace_source_after`,
`repository_outside_after`, declared-input, environment, and model snapshots
are present. The final isolation comparison reports zero failures, zero
warnings, and no committed path outside WORK_DIR.

The authoritative model is 36,903,140,320 bytes and verifies locally and
remotely as
`d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`.
Its recorded source is `unsloth/Qwen3.6-35B-A3B-GGUF`, revision
`10fcfcad3b0e6a9f34c382b1fe98195762dd1186`.

## Trace and retained-reference recovery

Capture `replay-inputs-20260802-01` contains 174 authenticated callback tensor
records (21,111,260 bytes) and five callback-invisible replay inputs (5,152
bytes). Its manifest SHA-256 is
`915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee`.
The assembler rehashed and decoded every record and found no missing replay
input.

The initially omitted retained-reference files were reconstructed only from
six authenticated callback payload slices using the pinned shared-writer
serialization contract. No scientific value was invented. The recovered
5,212,160-byte `tensors.bin` has SHA-256
`77a5e48c8a468381979c1c6ea89b70adf0ea25f45c2524355e75e71c18603f36`;
the recovered 6,480-byte `tensors.jsonl` has SHA-256
`ade44b1957dbc8425edc9ae36db4d499ba4aef49192fd88938b6cd48d65a462d`.
Both whole-file identities exactly match the immutable manifest.

The callback-disabled/callback-enabled equivalence run passed all 15 retained,
callback, and direct comparisons exactly. Tokens matched, absolute and relative
errors were zero, ULP distance was zero, and all writer queues reported zero
dropped records. Callback instrumentation is therefore authorized; this does
not by itself authorize the offline replay.

## Replay diagnostic

Local run `genuine-20260802-07` authenticated the complete input manifest,
reverified the model after replay, and passed all 67 gross semantic sentinels
for eight requested output-head rows. It did not replay all 248,320 output
rows. Its evidence grade is
`not_applicable_pre_gate_a_semantic_diagnostic`, Gate A is false, and
scientific use is disabled.

The largest observed normalized RMS error was `0.00913618` at ordinal 3698
(`l39_query_pre_rope`). The largest observed relative L2 error was
`0.0147876` at ordinal 3728 (`l39_attention_output`). The worst gross
maximum-absolute sentinel deviation was `0.563926076` at ordinal 3719
(`l39_attention_scores`). These are empirical observations comparing a
continuous dequantized-Q8 float64 replay with an empirical backend, not
universal bounds and not selected Gate-A tolerances.

The layer-38 route set and order match. The layer-39 set also matches, but the
captured order `[250, 248, 9, 246, 1, 92, 75, 241]` differs from continuous
ranking `[250, 9, 248, 246, 1, 92, 75, 241]`. This nominal set agreement is not
a route certificate.

## Implementation validation

The local suite completed with 294 passes, two explicit skips, zero failures,
and zero errors in 51.34 seconds. One skip required PyTorch, so the identical
hash-bound test was executed on the approved RunPod and passed independently
against PyTorch 2.8.0 float64 autograd: one pass, zero failures or warnings, in
3.15 seconds. `CUDA_VISIBLE_DEVICES` was empty, so this was a remote CPU test,
not a GPU numerical validation. It used a deterministic controlled fixture and
no genuine captured activation; it does not pass Gate A or establish a genuine
VJP. The remaining local skip is a non-scientific Windows symlink-fixture
creation limitation.

The VJP implementation also makes an explicit distinction between empirical
float16 cache state and an unrounded continuous current K/V edge. A dedicated,
authenticated cache-forward alignment artifact is still required before any
empirical Gate-A replay result could be reused for this VJP forward contract.

## Sealed pre-Gate-A suffix-VJP diagnostic

The corrected sealed run `genuine-pre-gate-a-20260802-02` used the authenticated
one-token capture, full-logit lowest-token-ID tie rule, authoritative GGUF, and
implementation freeze `ae5a9b0...`. It selected candidate 11 and competitor
1528 with nominal margin `2.0349301567681906`, emitted the required layer-38
and layer-39 MoE/output adjoints, and completed 12 finite-difference step
records in about 124 seconds on RunPod.

For the selected best steps, the reported maximum suffix-coordinate absolute
and relative errors were `4.581978026163558e-11` and
`5.019861901622943e-09`; the suffix-directional values were
`5.887462739551097e-11` and `9.699879591217868e-10`. The layer-38 MoE-input
coordinate values were `2.357697370669598e-13` and
`4.9778806695587535e-11`; the directional values were
`1.9047593363685777e-12` and `3.7767655260951807e-10`. The worst recorded
operation was `suffix_l38_output_to_margin`, with maximum step sensitivity
`1.0066022095717164e-09`.

These numbers are implementation diagnostics, not a scientific VJP pass.
Gate A is false, the empirical-float16 versus unrounded-current cache-forward
alignment artifact is absent, validation thresholds are disabled, and
`audit_pass_decision` is null. The first attempt is preserved separately as a
failure reproduction: its computation completed, but CSV packaging rejected a
genuine tuple until a tested list/tuple interface fix was committed.

## Direct answers to the required scientific questions

1. **Was a genuine replayable layer-38-to-39 trace captured?** Yes, for one
   teacher-forced smoke token. The input-complete trace authenticates exactly;
   scientific offline replay remains Gate-A-blocked.
2. **Did callback instrumentation change model outputs?** No observed change.
   All 15 comparisons were exact, with zero absolute, relative, and ULP error
   and zero dropped records.
3. **Can the two-layer suffix be replayed offline?** It executes as a partial
   eight-row continuous semantic diagnostic, but is not yet a
   Gate-A-authorized scientific replay.
4. **Do analytical VJPs agree with finite differences?** No pass decision was
   evaluated. The sealed one-token pre-Gate-A diagnostic observed small
   discrepancies: its 12 step records have best-step relative errors no larger
   than `5.019861901622943e-09` across the tested suffix/layer-38 checks.
   Thresholds were disabled, Gate A is false, and cache-forward alignment is
   unresolved, so this is not a Grade-B agreement result.
5. **What is the K=2 down-only exact-activation proof/residual ratio?**
   Unavailable; the genuine Grade-B1 oracle has not run.
6. **Does D4/D6 signed refinement still work across two layers?** Unavailable.
7. **Which layer dominates traffic and uncertainty?** Unavailable.
8. **Do signed layer contributions cancel or reinforce?** Unavailable.
9. **Is exact or higher-precision gate required for acceptable candidate
   quality?** The authenticated inherited baseline shows low-precision gate
   approximation was destructive, but this experiment has not produced a new
   asymmetric-precision result.
10. **What is the best gate/up/down asymmetric precision combination?**
    Unavailable.
11. **How much routed residual traffic does it save?** Unavailable.
12. **Does signed directional SwiGLU materially improve over coordinate
    boxes?** Unavailable scientifically; controlled implementation tests do not
    answer the genuine question.
13. **Which nonlinear remainder term dominates?** Unavailable.
14. **What dynamic-adjoint rank is required?** Unavailable.
15. **Which basis method performs best?** Unavailable.
16. **Do landmarks improve traffic?** Unavailable.
17. **What static storage is required?** No selected genuine operating point
    exists, so the required static storage is unavailable.
18. **Does fixed-route K=2 certify tokens rigorously?** Not evaluated.
19. **Which operation dominates K=2 bound growth?** Not evaluated.
20. **Can the layer-39 router set be certified?** Not evaluated. Nominal route-
    set agreement in one replay diagnostic is not a stability certificate.
21. **Is complete vocabulary coverage maintained?** No scientific certificate
    exists. Run 07 replayed only 8 of 248,320 head rows.
22. **Were there containment failures?** Not evaluated; no genuine certificate
    was attempted.
23. **Were there false certificates?** Not evaluated; no genuine certificate
    was attempted.
24. **Is the result validation-only or genuinely held out?** Pre-Gate-A
    validation/diagnostic only. Held-out data remains unopened.
25. **What is the single most fruitful following experiment?** Freeze and
    test an a-priori scale- and operation-aware Gate-A replay agreement
    contract together with the empirical-float16 versus unrounded-current
    cache-forward alignment artifact; only after both pass promote/rerun the
    genuine VJP audit and proceed to the Grade-B1 K=2 down oracle.

## Verdicts

- TWO-LAYER TRACE: **COMPLETE** for the one-token authenticated smoke trace
- K2 EXACT-ACTIVATION DOWN GEOMETRY: **BLOCKED**
- PROJECTION-ASYMMETRIC FINAL-MoE: **BLOCKED**
- SIGNED DIRECTIONAL SWIGLU: **BLOCKED**
- DYNAMIC-ADJOINT BASIS: **BLOCKED**
- K2 FIXED-ROUTE CERTIFICATE: **BLOCKED**
- K2 ROUTER STABILITY: **BLOCKED**
- DATABASE SCALABILITY: **BLOCKED**
- PRIMARY VERDICT: **SCIENTIFICALLY BLOCKED**

Proof bytes, proof/residual and proof/Q8 ratios, certification rates,
route-certificate rates, containment failures, false certificates, and
held-out statistics are unavailable rather than numeric zero.

## RunPod stop and billing state

Approved fallback Pod `ybg590yz3srvx5` used one NVIDIA RTX PRO 6000 Blackwell
Server Edition GPU at $1.99/hour, a 30 GB container disk, and retained 600 GB
network volume `cywrify8o4` mounted at `/workspace`. After both compact VJP
runs were retrieved, the official RunPod control plane reported the Pod
`EXITED`; GPU billing is inactive. The Pod was not deleted, and the network
volume was neither deleted nor resized.

The immediate three-hour Pod billing query returned `$0.8751184511929751` for
the fallback and `$0.9700084524229169` across both Pods, but the final partial
hour had not yet appeared. These are billing snapshots, not asserted final
lifetime costs. The current partial-day network-volume query returned
`$0.5250000022351742`; persistent storage billing intentionally continues.

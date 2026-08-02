# K=2 signed-directional experiment report

Status: **SCIENTIFICALLY BLOCKED AT GATE A**.

The experiment has captured and authenticated a genuine replay-input-complete
one-token layer-38-to-39 trace. Callback instrumentation is exactly equivalent
to the callback-disabled execution. A continuous dequantized-Q8 float64 suffix
implementation completed a partial-output-head semantic diagnostic, but no
scale-aware Gate-A replay threshold was selected and scientific replay use is
disabled. Consequently, no genuine VJP, K=2 oracle, certificate, or held-out
statistic is claimed.

## Provenance

- `source_parent_commit`:
  `f957a5f78faa1cf66cfbec487daf4590e0b1956b`
- `source_experiment_head`:
  `39206f5afaf96474f6edb5bbb7c2bc831c4e88ac`
- `new_experiment_head`: not yet distinct at this audit point; branch
  `agent/rankbounds-k2-signed-directional-v1` still points to
  `39206f5afaf96474f6edb5bbb7c2bc831c4e88ac`

The source experiment is exactly one commit ahead of the parent scientific
checkpoint, with the parent as merge base. This is the expected parent-child
relationship, not an integrity failure. No commit was reset, rewritten, or
force-updated.

The start-of-experiment integrity snapshot passed. The required completion
`source_after`, `final_down_source_after`, `trace_source_after`, and
`repository_outside_after` snapshots are not yet present, so final unchanged-
input confirmation remains pending and is not claimed here.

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

The local suite completed with 279 passes, two explicit skips, zero failures,
and zero errors in 38.73 seconds. One skip required PyTorch, so the identical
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
4. **Do analytical VJPs agree with finite differences?** Controlled tests,
   including independent PyTorch float64 autograd, pass. A genuine captured-
   activation VJP and finite-difference audit is unavailable.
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
25. **What is the single most fruitful following experiment?** Freeze an
    a-priori scale- and operation-aware Gate-A replay agreement contract,
    produce the dedicated empirical-float16 versus unrounded-current cache-
    forward alignment artifact, and only after those pass run the genuine VJP
    finite-difference audit and Grade-B1 K=2 down oracle.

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

## RunPod billing state at audit time

The approved fallback Pod `ybg590yz3srvx5` was running at audit time with one
NVIDIA RTX PRO 6000 Blackwell Server Edition GPU at $1.99/hour, a 30 GB
container disk, and the retained 600 GB network volume `cywrify8o4` mounted at
`/workspace`. It must be stopped before completion to end GPU billing. This
section must be replaced by the root agent with a freshly verified final
stop/billing state; the persistent volume must remain intact.

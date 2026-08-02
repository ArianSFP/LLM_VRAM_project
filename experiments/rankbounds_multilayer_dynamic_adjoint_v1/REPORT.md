# Multilayer dynamic-adjoint certification report

## Outcome

The final scientific objective is **SCIENTIFICALLY BLOCKED** in this corpus: genuine traces cover only layer 39 and contain no downstream adjoints, so no deployable suffix of four or more layers can be evaluated without a new trace capture. This is not replaced by nominal Jacobian evidence. Stage A and Stage B are reported below only when their completed run summaries authenticate every declared table.

Source commit: `f957a5f78faa1cf66cfbec487daf4590e0b1956b`  
Model SHA-256: `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`  
Held-out: **not opened; no fresh held-out statistic exists**

## Stage verdicts

- FLOAT16 FINAL-DOWN: **PROMISING** - COMPLETE_ARTIFACT_SCIENTIFIC_RESULT: summary and declared tables authenticated. Authenticated source-emitted logical-payload progression gate: **True**. Concrete-page comparison: **False** (diagnostic only; it does not control progression or this verdict).
- COMPLETE FINAL-MoE: **INEFFECTIVE** - COMPLETE_ARTIFACT_SCIENTIFIC_RESULT: summary and declared tables authenticated
- EXACT-ACTIVATION SUFFIX GEOMETRY: **BLOCKED** - K=1 has the static final-head direction but was not authorized past Stage B; K>=2 lacks downstream adjoints and layers 0-38 activations.
- DYNAMIC-ADJOINT BASIS: **BLOCKED** - no genuine adjoint training samples.
- DEPLOYABLE DOWN-ONLY SUFFIX: **BLOCKED** beyond K=1 - multilayer bound-audit activations are absent.
- DEPLOYABLE COMPLETE-MoE SUFFIX: **BLOCKED** beyond K=1 - same trace limitation plus nonlinear propagation is unevaluated.
- STATIC STORAGE TRADE: **BLOCKED** as a runtime trade - static capacity is computed, but traffic benefit cannot be measured without trained bases.
- STATE CONTINUITY: **BLOCKED** - a token decision does not restore exact hidden or KV state.
- PRIMARY VERDICT: **SCIENTIFICALLY BLOCKED**.

## Direct answers

1. **Does FLOAT16_UPWARD preserve the complete final-down certificate?** 1.0 conditional certification; the run-selected encoding was `FLOAT16_UPWARD`. The authenticated source-emitted logical-payload progression gate was **True**. The concrete-page comparison was **False**, but is diagnostic only and does not control progression or the FLOAT16 verdict. The result is publishable only when the run state above is COMPLETE.
2. **What are its p50 and p95 proof bytes?** Logical: 3,992,880 bytes (3.81 MiB) p50 and 4,546,435 bytes (4.34 MiB) p95. Concrete page layout: 4,292,608 bytes (4.09 MiB) p50 and 12,881,101 bytes (12.28 MiB) p95.
3. **Does it beat complete six-bit final-down transfer?** Logical-median comparison: True. Concrete-page-median diagnostic: True. The separate page diagnostic also compares p95 with the 8,912,896-byte Q8 baseline; it does not control the progression gate or verdict. Authenticated six-bit baseline is 6,291,520 bytes.
4. **Can complete final routed MoE be certified directionally?** unavailable_no_correct_candidates conditional certification for the selected B5 method; Stage-B gate: **False**.
5. **Which projection dominates final-MoE cost?** The complete binary64 folded-G output-head interval pass dominates executed proof traffic; its 4,068,474,880-byte logical payload dwarfs the 51,456-byte gate/up/down proof metadata. This is an output-margin scan cost, not a routed projection. Within the routed metadata, down is the largest component.
6. **Which SwiGLU bound is tightest and sound?** coordinate_interval; controlled interval/Taylor tests alone are not validation evidence.
7. **Exact-activation proof/residual ratios at K=1,2,4,8,16,40?** **NOT AVAILABLE** at K=1 because the authenticated Stage-A/Stage-B handoff is incomplete. K>=2 remains unavailable because downstream adjoints and layer activations are absent.
8. **Does local geometry scale favourably?** **NOT ESTABLISHED**.
9. **How rapidly does rigorous uncertainty grow?** **NOT MEASURED** beyond one exact checkpoint.
10. **How many layers certify deployably?** Only the existing final-down K=1 primitive is established; no multi-layer suffix result exists.
11. **Which operations dominate bound growth?** **NOT MEASURED**; the first unsupported transition for K>=2 is the layer-38 GDN/SSM path and its required bound-audit state.
12. **Best adjoint basis?** **NOT TRAINED**.
13. **Required rank by layer/projection?** **NOT MEASURED**.
14. **Do landmarks improve traffic?** **NOT MEASURED**.
15. **Selected static storage?** No dynamic-adjoint operating point is selected. Capacity-only `R^T B` projections are in `storage_budget_pareto.csv`; rank 256 occupies 22.562 GiB. A literal complete FLOAT16 candidate-major final-down norm database would instead require 28.720 TiB (855.7x this Q8 model). It lies outside the declared 100x sweep, whose maximum is 3.356 TiB, so the validation pilot is an on-demand emulation rather than a built universal database.
16. **Runtime savings at 1x/3x/10x/30x/100x storage?** **NOT MEASURED**; those rows are capacity projections, not Pareto evidence.
17. **Where do returns diminish?** **NOT ESTABLISHED**.
18. **Percentage of full routed residual traffic eliminated?** Genuine multi-layer elimination is **NOT ESTABLISHED**. As an accounting-only diagnostic, the 40-layer complete routed-MoE six-bit baseline is 754,982,400 bytes. Stage A saves 2,298,640 bytes at its selected median, equal to 0.304463% of that baseline. This is not a multi-layer certificate or a measured suffix saving.
19. **Which layers/experts require fallback?** **NOT MEASURED**.
20. **Does gate/up uncertainty destroy down-only savings?** Stage B failed its gate. 
21. **How often is the router set certified?** **NOT RUN**; router stability was correctly deferred until fixed-route suffix success.
22. **How long can token chains run without exact restoration?** **NOT ESTABLISHED**. The current result certifies a token decision, not hidden/KV state.
23. **Accounting-only optimum restoration interval?** The authenticated final-down-local accounting sweep selects the best tested H=16 at 4,549,936 bytes (4.34 MiB) per token, among H=[1, 2, 4, 8, 16]. This is accounting-only: it is not evidence that hidden/KV state remains feasible to H, is not rigorous H>1 state propagation, and is not measured backend performance.
24. **Containment failures?** 0 in completed Stage A; 0 in completed Stage B.
25. **False certificates?** 0 in completed Stage A; 0 in completed Stage B.
26. **Held out or validation-only?** Validation-only. The synthetic held-out preflight passed, but authorization remains closed and evaluated zero held-out positions.
27. **Most fruitful next experiment?** Capture whole-sequence training/validation traces for layers 0-38 plus authenticated downstream VJPs, beginning with one smoke token and K=2. First test the exact-activation oracle gate; only then train residual-induced adjoint bases or attempt rigorous state propagation.

## Evidence boundary

Unavailable fields are written as `NOT_AVAILABLE`, `NOT_RUN`, `PENDING`, or `BLOCKED`; they are never converted to numeric zero. Grade B/B1 capability and oracle rows are not described as deployable certificates. All complete-vocabulary Grade-B2 claims require the corresponding completed run and soundness audit.

## Stage-B traffic contract

The Stage-B gate charges one complete cache-cold binary64 folded-G interval pass of 4,068,474,880 bytes (4.068 GB), in addition to residual metadata and survivor refinement. A fused or permanently resident head is retained only as a hypothetical projection and cannot pass the executed gate. Post-decision audit passes are scientific audit traffic and remain separately disclosed.

## Integrity note

All three declared source experiments and the authoritative GGUF passed their
final equality checks. No tracked file outside this experiment changed. The
repository-wide status comparison is separately blocked by an untracked
`infra/` tree that appeared after the before snapshot; it was preserved as
potentially user-owned concurrent work and excluded from this experiment.

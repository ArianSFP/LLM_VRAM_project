# Survivor Signed Certificate Report

This report is fail-closed. Oracle geometry is diagnostic Grade B only and never contributes to a deployable Grade-B2 claim.

- Source: `agent/rankbounds-folded-mips-certificate-v1` at `ab7572fab6a0e2864c6234dc9199d0aa60c163e8`
- Model SHA-256: `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`
- Evidence correction: **ORACLE_RECLASSIFICATION_REQUIRED**
- Continuation gate: **fail**
- Final validation gate: **fail**
- Test opened: **false**
- Primary verdict: **SCIENTIFICALLY BLOCKED**
- Protocol freeze blockers: **5**

## Isolation audit

All 56,100 readable repository files outside this WORK_DIR match their before
records exactly; the source, dual-source, trace-source, and repository-wide
aggregate SHA-256 values are unchanged, with zero readable files added,
removed, or changed. Strict isolation nevertheless fails closed because nine
pre-existing pytest-cache directories could not be enumerated. A transient
16-file bytecode-cache incident was removed and is recorded in
`provenance/integrity_incidents.json`; procedural perfect isolation is not
claimed.

## Direct answers

### 1. Which source results required oracle reclassification?

{"aggregate_correction_direct_pair_l2": {"conditional": 0.0967741935483871, "maximum_survivors": 1293, "median_survivors": 4.0, "p95_survivors": 85.6, "unconditional": 0.09375}, "aggregate_correction_width_one": {"conditional": 0.3870967741935484, "maximum_survivors": 95, "median_survivors": 1.0, "p95_survivors": 13.25, "unconditional": 0.375}, "exact_activation_contracted_factor_scan": {"conditional": 1.0, "maximum_survivors": 1, "median_survivors": 0.0, "p95_survivors": 0.0, "unconditional": 0.96875}}

### 2. Did any allegedly deployable source path use unavailable exact runtime correction?

True

### 3. Does the true expert-side factor reproduce the signed centre correctly?

{"claim_scope": "the low-rank centre alone is approximate; the centre plus its outward explicit residual interval encloses the signed correction", "containment_failures": 0, "expert_records_checked": 145, "source_down_splits_reconstructed_exactly": true, "status": "verified_as_signed_centre_plus_explicit_residual_enclosure"}

### 4. Which H construction gives the smallest survivor sets?

{"deterministic_tie_break": "folded_uniform_true_T_columns", "material_winner": null, "reason": "both evaluated bases at every rank left all 248,319 competitors"}

### 5. What rank is optimal?

{"reason": "ranks 4, 8, 16, and 32 produced no survivor reduction over rank 0", "selected_rank": 0, "selection_status": "traffic-minimizing tie-break only"}

### 6. What is the coarse conditional certificate rate?

0.0

### 7. What are median, p95, and maximum coarse survivors?

{"maximum_coarse_survivors": 248319, "median_coarse_survivors": 248319.0, "p95_coarse_survivors": 248319.0}

### 8. How many tokens certify at direct-D 4-bit?

not_run

### 9. How many require sparse corrections?

not_run

### 10. How many require complete 6-bit D?

not_run

### 11. How many require exact D?

not_run — direct-D cascade unavailable

### 12. How many remain ambiguous after exact D?

{"all_positions": "not_run \u2014 exact-D progression unavailable", "correct_candidate_positions": "not_run"}

### 13. Does progressive signed column refinement reduce survivor traffic?

{"reason": "coarse continuation gate failed survivor geometry or modeled D6 payload economics", "status": "not_run"}

### 14. How many columns are normally needed?

{"reason": "coarse continuation gate failed survivor geometry or modeled D6 payload economics", "status": "not_run"}

### 15. Does a metric library recover useful width-one tightness?

{"conclusion": "no learned diagonal metric dictionary was evaluated; fixed alpha=1 Young bounds are not a learned metric result", "fixed_young_alpha_1_rows": 0, "reason": "only fixed alpha=1 Young pilot evaluated", "status": "not_run"}

### 16. Which Hölder norms are useful?

{"reason": "coarse continuation gate failed survivor geometry or modeled D6 payload economics", "status": "not_run"}

### 17. Is upper nonnegative factorisation economical?

{"reason": "train-only candidate/expert residual matrix support was not constructed; validation fitting prohibited", "status": "not_run"}

### 18. Does signed low rank plus nonnegative tail improve further?

{"reason": "upper-NMF remains diagnostic", "status": "not_run"}

### 19. Do one-sided activation covers generalise?

{"reason": "64 train positions are insufficient for authenticated candidate/expert cover expansion", "status": "not_run"}

### 20. Do sound intersections materially improve certification?

{"reason": "coarse continuation gate failed survivor geometry or modeled D6 payload economics", "status": "not_run"}

### 21. Does top-C certification correct shadow top-one mistakes?

{"conclusion": "C>1 target containment is Grade-A post-hoc diagnostic only; full candidate proofs were not run", "rows": [{"candidate_set_size": 1, "certification_status": "evaluated_top1", "target_containment": 31}, {"candidate_set_size": 2, "certification_status": "not_run_full_candidate_proofs", "target_containment": 32}, {"candidate_set_size": 4, "certification_status": "not_run_full_candidate_proofs", "target_containment": 32}, {"candidate_set_size": 8, "certification_status": "not_run_full_candidate_proofs", "target_containment": 32}], "status": "top1_only"}

### 22. Final conditional and unconditional certification rate?

{"conditional": null, "status": "not_run because the continuation gate failed", "unconditional": null}

### 23. Median and p95 proof bytes?

{"coarse_scan_median": 15893504.0, "coarse_scan_p95": 15893504.0, "post_cascade_median": null, "post_cascade_p95": null, "post_cascade_status": "not_run because the continuation gate failed"}

### 24. What static database size is projected?

{"GiB": 3675.390625, "TiB": 3.5892486572265625, "bytes": 3946420633600, "pages_4k": 963481600, "scope": "candidate_major_G_block_norms_float32_upward"}

### 25. Did the continuation gate pass?

False

### 26. Did the final validation gate pass?

False

### 27. Was test opened?

False

### 28. Is future Grade-C work justified?

False

### 29. Most fruitful next mathematical technique?

Construct a genuine candidate-major direct-pair residual pilot, or a verified one-sided low-rank upper factorisation of its absolute tail. The hidden-side node/operator norm erased all row specificity and left the complete vocabulary unresolved at every tested rank.

## Protocol status

Uncompleted requested methods are recorded as `not_evaluated` in `PROTOCOL_LIMITATIONS_AUDIT.md`; they are neither negative measurements nor zero-valued substitutes and they block test freeze.

## Inventory

Tables: 38 required, all emitted.

Plots: 23 required, all emitted.

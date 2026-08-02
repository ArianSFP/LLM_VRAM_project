# Folded-MIPS certificate report

## Outcome

Primary verdict: **ECONOMICALLY INEFFECTIVE**. Validation gate: **not_run**. The new-method test split remains closed.

The complete sequential scan covers the vocabulary, but its winning factor-pilot radius is the exact activation-contracted residual absolute oracle. Under the declared evidence rules this is Grade B diagnostic geometry, not a Grade-B2 token certificate, and it is excluded from operating-point freeze decisions.

## Direct answers

1. **Which shared vocabulary factorisation has the fastest residual decay?** Residual Frobenius decay was not reported, so no method can be named the fastest residual-decay factorisation. At rank 128, the lowest measured p95 signed-centre error was `correction_query_svd_train` (0.07827).

2. **Is correction-only factorisation better than factoring G alone?** On measured p95 signed-centre error, correction-only has lower median p95 centre error. This is reconstruction evidence, not a token certificate comparison.

3. **Is joint full-score factorisation accurate enough to support indexed MIPS?** Not established. Joint factor reconstruction was measured, but no exact Threshold/WAND/cone benchmark ran and the deployed residual geometry remains unavailable.

4. **How many factor dimensions are needed?** No deployable dimension requirement was established. The oracle-only scan selected rank 0, which cannot determine the rank needed by a static certificate.

5. **Do route-frequency or margin weights help?** Routing-frequency and margin-weighted factorisations were not executed.

6. **Does minimax greedy basis learning outperform SVD?** Minimax greedy basis learning was not executed, so it cannot be compared with SVD.

7. **Do candidate-specific factors materially help?** Candidate-specific factors were not executed.

8. **How much tighter are direct pair norms than rowwise triangle bounds?** Across 84 recorded diagnostic pairs, the median direct-pair/rowwise radius ratio was 0.7037, a 29.6% median reduction.

9. **How much do blockwise pair norms help?** Blockwise direct-pair norms were not executed on genuine validation data.

10. **Which Holder norm wins most often?** No genuine Holder winner distribution is available.

11. **How much does a learned metric dictionary recover of the width-one oracle?** The metric dictionary was not trained; recovery of the width-one oracle is unavailable.

12. **Does intersecting multiple sound factorisations materially tighten margins?** Multiple sound factorisations were not intersected on genuine validation data.

13. **What full-vocabulary conditional certificate rate is achieved?** Deployable conditional Grade-B2 rate: 9.7%. The Grade-B oracle-only clearance was 100.0% conditional and 96.9% unconditional.

14. **How many competitors survive the factor screen?** Median 4.0, p95 85.59999999999998, maximum 1293.

15. **Does a blocked sequential scan beat the previous vocabulary tree in traffic?** The blocked rank-0 oracle-baseline scan used a median 485 pages versus 144,566 for the source tree (298.1x fewer). This does not establish deployable traffic.

16. **Does the Threshold Algorithm exactly reproduce the scan while reading fewer pages?** Threshold search was not executed; exact reproduction and page savings are unavailable.

17. **Do MaxScore or WAND improve further?** MaxScore, WAND, and Block-Max WAND were not executed.

18. **Does a cone tree beat the sequential scan?** Cone-tree search was not executed.

19. **Does a low-dimensional polyhedral atlas generalise?** The low-dimensional polyhedral atlas was not executed.

20. **How many surviving competitors require direct-D?** Direct-D was not run on full-vocabulary scan survivors.

21. **Does 4-bit plus sparse signed correction beat a complete 6-bit D stage?** Sparse signed corrections were not executed, so no comparison with complete 6-bit D is available.

22. **How often is exact D required?** Exact D was not executed on survivor sets; its fallback frequency is unavailable.

23. **How many correct-candidate positions remain uncertified after exact D?** Uncertified correct-candidate positions after exact D are unavailable because that stage did not run.

24. **What is the median and p95 proof traffic?** Deployable runtime proof traffic is unavailable. The oracle-only complete scan measured median 1,986,560 bytes and p95 1,986,560 bytes.

25. **What complete static storage would the selected method require?** The complete float64 global direct-pair-norm projection is 114.858 TiB (30,831,916,570 4-KiB pages); it was not built.

26. **Did the validation gate pass?** No. Gate status is `not_run`; missing/failed fields: conditional_grade_b2_certificate_rate, median_runtime_proof_bytes, p95_runtime_proof_bytes, exact_D_fallback_rate, unresolved_after_exact_D_correct_candidate_rate.

27. **Is a full static database build justified?** No. A complete multi-TiB build is not justified without measured deployable survivor reduction and proof traffic.

28. **Is future authoritative dynamic-Q8 Grade-C work justified?** No. Future authoritative dynamic-Q8 Grade-C work is not justified until a deployable continuous Grade-B2 operating point passes the gate.

29. **What is the single most fruitful next mathematical step?** Convert the strongest non-oracle direct-pair bound into a hash-bound page layout and measure complete per-position traffic before adding indices.

## Verdicts

- Shared vocabulary factor: `MARGINAL`

- Direct pair residual bounds: `INEFFECTIVE`

- Metric library: `INEFFECTIVE`

- Exact search: `SEQUENTIAL_SCAN_BEST`

- Direct-D refinement: `BLOCKED`

- Primary: `ECONOMICALLY INEFFECTIVE`

## Evidence discipline

All unavailable stages are `status=not_run`; unavailable quantities are never replaced by zero. Grade A candidate agreement, Grade B oracle geometry, Grade-B2 complete-vocabulary certificates, and future Grade C remain distinct.

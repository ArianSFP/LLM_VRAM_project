# Genuine-activation NVMe sealing report

## Evidence boundary

This report uses `genuine_activation_nvme_screening` evidence from model SHA-256 `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`. It is a low-memory NVMe screening result, not a production-backend throughput claim.

The validation-selected operating point was `high2_centered` / `activation_pca` / rank `0` / `16`-bit coefficients / `float32`. Test observations were admitted only after that selection.

Captured evidence: 8 sequences and 16 committed tokens; all declared layers=`True`, all eight selected experts=`True`. The untouched test split has 2 sequences and 4 committed tokens.

Soundness gate: 733335 passed audit rows, 1 not applicable, and zero failures. Source `summary.json` SHA-256: `360d9d441a0e056a57b107f3c7e1dfb986a1326114c53df4c36959f53ad70cd7`.

All confidence intervals are whole-sequence clustered. With this small held-out sequence count they are explicitly screening-level.

## How far unsealed rows were from sealing at ranks 0–64

Endpoint deficit is the outward interval excess beyond the target rounding cell, measured in that row's local ULP. Quantiles are true all-layer pooled conservative histogram-bin upper bounds. `Centre wrong` means shrinking the radius alone cannot seal the row. `Improved` and Δ deficit compare rows still unresolved at both adjacent ranks.

| Bound grade | Projection | Rank | Unsealed rows | Centre wrong | p50 ULP upper | p90 ULP upper | p95 ULP upper | p99 ULP upper | ≤1 ULP | ≤4 ULP | ≤8 ULP | Mean radius shrink ULP | Mean Δ deficit ULP | Improved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ideal_geometry | down | 0 | 2,621,440 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | Unavailable | Unavailable |
| ideal_geometry | gate | 0 | 646,723 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | Unavailable | Unavailable | Unavailable |
| ideal_geometry | gate_up_pooled_rows | 0 | 1,293,446 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 0.00% | 0.00% | 0.00% | Unavailable | Unavailable | Unavailable |
| ideal_geometry | up | 0 | 646,723 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 0.00% | 0.00% | 0.00% | Unavailable | Unavailable | Unavailable |
| ideal_geometry | down | 4 | 2,621,440 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | 1.939e+07 | 100.00% |
| ideal_geometry | gate | 4 | 646,723 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 2.126e+08 | 100.00% |
| ideal_geometry | gate_up_pooled_rows | 4 | 1,293,446 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 3.089e+08 | 100.00% |
| ideal_geometry | up | 4 | 646,723 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 4.051e+08 | 100.00% |
| ideal_geometry | down | 8 | 2,621,440 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | 1.672e+07 | 100.00% |
| ideal_geometry | gate | 8 | 646,723 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 2.741e+07 | 100.00% |
| ideal_geometry | gate_up_pooled_rows | 8 | 1,293,446 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 4.446e+07 | 100.00% |
| ideal_geometry | up | 8 | 646,723 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 6.151e+07 | 100.00% |
| ideal_geometry | down | 16 | 2,621,440 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | 3.167e+07 | 100.00% |
| ideal_geometry | gate | 16 | 646,723 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 4.97e+06 | 100.00% |
| ideal_geometry | gate_up_pooled_rows | 16 | 1,293,446 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 7.529e+06 | 100.00% |
| ideal_geometry | up | 16 | 646,723 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 1.009e+07 | 100.00% |
| ideal_geometry | down | 32 | 2,621,440 | 100.00% | 1.898e+08 | 7.593e+08 | 1.519e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | 1.979e+08 | 5.217e+07 | 100.00% |
| ideal_geometry | gate | 32 | 646,723 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | 4.121e+08 | 1.037e+07 | 100.00% |
| ideal_geometry | gate_up_pooled_rows | 32 | 1,293,446 | 100.00% | 2.684e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | 4.121e+08 | 1.847e+07 | 100.00% |
| ideal_geometry | up | 32 | 646,723 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 2.657e+07 | 100.00% |
| ideal_geometry | down | 64 | 2,621,440 | 100.00% | 1.342e+08 | 7.593e+08 | 1.519e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | 8.615e+07 | 100.00% |
| ideal_geometry | gate | 64 | 646,723 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 1.85e+07 | 100.00% |
| ideal_geometry | gate_up_pooled_rows | 64 | 1,293,446 | 100.00% | 2.684e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 3.348e+07 | 100.00% |
| ideal_geometry | up | 64 | 646,723 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 0.00% | 0.00% | 0.00% | Unavailable | 4.846e+07 | 100.00% |
| mathematical_sound | down | 0 | 2,621,440 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | Unavailable | Unavailable |
| mathematical_sound | gate | 0 | 646,723 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.215e+10 | 0.00% | 0.00% | 0.00% | Unavailable | Unavailable | Unavailable |
| mathematical_sound | gate_up_pooled_rows | 0 | 1,293,446 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 0.00% | 0.00% | 0.00% | Unavailable | Unavailable | Unavailable |
| mathematical_sound | up | 0 | 646,723 | 100.00% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 0.00% | 0.00% | 0.00% | Unavailable | Unavailable | Unavailable |
| mathematical_sound | down | 4 | 2,621,440 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | 1.939e+07 | 100.00% |
| mathematical_sound | gate | 4 | 655,360 | 98.68% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 1.32% | 1.32% | 1.32% | 1.974e-277 | 2.098e+08 | 98.68% |
| mathematical_sound | gate_up_pooled_rows | 4 | 1,310,720 | 98.68% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.215e+10 | 1.32% | 1.32% | 1.32% | 1.974e-277 | 3.048e+08 | 98.68% |
| mathematical_sound | up | 4 | 655,360 | 98.68% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 1.32% | 1.32% | 1.32% | 1.974e-277 | 3.998e+08 | 98.68% |
| mathematical_sound | down | 8 | 2,621,440 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | 1.672e+07 | 100.00% |
| mathematical_sound | gate | 8 | 655,360 | 98.68% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 1.32% | 1.32% | 1.32% | 2.621e-277 | 2.705e+07 | 98.68% |
| mathematical_sound | gate_up_pooled_rows | 8 | 1,310,720 | 98.68% | 2.684e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 1.32% | 1.32% | 1.32% | 2.621e-277 | 4.388e+07 | 98.68% |
| mathematical_sound | up | 8 | 655,360 | 98.68% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 1.32% | 1.32% | 1.32% | 2.621e-277 | 6.07e+07 | 98.68% |
| mathematical_sound | down | 16 | 2,621,440 | 100.00% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | 3.167e+07 | 100.00% |
| mathematical_sound | gate | 16 | 655,360 | 98.68% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 1.32% | 1.32% | 1.32% | 3.43e-277 | 4.904e+06 | 98.68% |
| mathematical_sound | gate_up_pooled_rows | 16 | 1,310,720 | 98.68% | 2.684e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 1.32% | 1.32% | 1.32% | 3.43e-277 | 7.429e+06 | 98.68% |
| mathematical_sound | up | 16 | 655,360 | 98.68% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 1.32% | 1.32% | 1.32% | 3.43e-277 | 9.955e+06 | 98.68% |
| mathematical_sound | down | 32 | 2,621,440 | 100.00% | 1.898e+08 | 7.593e+08 | 1.519e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | 5.217e+07 | 100.00% |
| mathematical_sound | gate | 32 | 655,360 | 98.68% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 1.32% | 1.32% | 1.32% | 5532 | 1.023e+07 | 98.68% |
| mathematical_sound | gate_up_pooled_rows | 32 | 1,310,720 | 98.68% | 2.684e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 1.32% | 1.32% | 1.32% | 2766 | 1.823e+07 | 98.68% |
| mathematical_sound | up | 32 | 655,360 | 98.68% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 1.32% | 1.32% | 1.32% | 5.038e-277 | 2.622e+07 | 98.68% |
| mathematical_sound | down | 64 | 2,621,440 | 100.00% | 1.342e+08 | 7.593e+08 | 1.519e+09 | 8.59e+09 | 0.00% | 0.00% | 0.00% | Unavailable | 8.615e+07 | 100.00% |
| mathematical_sound | gate | 64 | 655,360 | 98.68% | 1.898e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 1.32% | 1.32% | 1.32% | 8.198e-277 | 1.826e+07 | 98.68% |
| mathematical_sound | gate_up_pooled_rows | 64 | 1,310,720 | 98.68% | 2.684e+08 | 1.074e+09 | 2.147e+09 | 1.215e+10 | 1.32% | 1.32% | 1.32% | 8.198e-277 | 3.304e+07 | 98.68% |
| mathematical_sound | up | 64 | 655,360 | 98.68% | 2.684e+08 | 1.519e+09 | 3.037e+09 | 1.718e+10 | 1.32% | 1.32% | 1.32% | 8.198e-277 | 4.782e+07 | 98.68% |

Deficit source: `seal_deficit_overall_by_rank.csv`; status=`available`; quantile scope=`true_all_layer_pooled_conservative_histogram_upper_bound`. preferred authenticated all-layer pooled deficit artifact

`gate_up_pooled_rows` concatenates gate and up row populations; it is not an unresolved-row union.

The `ideal_geometry` rows are the exact-coefficient, tail-only control and therefore answer the specific question of whether simply adding rank directions is geometrically plausible. The mathematical-sound rows include declared arithmetic and metadata effects.

**More-rank assessment:** Inconclusive: rank 32→64 progress is mixed. Higher ranks may help some rows, but the observed decay does not support claiming that more rank alone will make the method economical. At rank 64, 100.00% of unsealed rows had a centre outside the target cell, so radius shrink alone could not rescue those rows at that step.

### Activation-PCA data-rank limitation

Authenticated training coverage contains 4 whole training sequences × 2 committed tokens/sequence = 8 committed training tokens.

Gate/up therefore has only 8 authenticated `x_gu` samples per layer and at most 8 data-supported activation-PCA directions. Every requested direction above 8 is a deterministic orthonormal completion direction, not a direction learned from additional activation samples.

Down has 8 tokens × 8 selected experts = 64 authenticated `x_down` samples per layer and thus at most 64 data-supported activation-PCA directions.

Consequently, the gate/up rank-8→64 tail cannot be treated as evidence against a better-trained high-rank activation PCA. The observed effect of the current completion directions is classified as `mixed_rank_decay`; it cannot be generalized to a better-trained high-rank PCA. Higher-rank PCA efficacy requires more independent training activations, not merely evaluation at a larger requested rank.

Rank-support source: `authenticated_trace_coverage.csv_train_rows`. Completion contract: StreamingGram.principal_basis retains the thin-factor spectral basis and deterministically orthonormally completes any requested columns beyond the effective training-data eigenspace.

## Required decision questions

### 1. Ranks for 90%, 99%, and 99.9% row sealing

| Layer | Gate r90/r99/r99.9 | Up r90/r99/r99.9 | Down r90/r99/r99.9 |
| --- | --- | --- | --- |
| 0 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 1 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 2 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 3 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 4 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 5 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 6 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 7 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 8 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 9 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 10 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 11 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 12 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 13 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 14 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 15 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 16 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 17 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 18 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 19 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 20 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 21 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 22 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 23 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 24 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 25 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 26 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 27 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 28 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 29 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 30 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 31 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 32 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 33 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 34 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 35 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 36 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 37 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 38 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |
| 39 | >64 / >64 / >64 | >64 / >64 / >64 | >64 / >64 / >64 |

A value such as `>64` means the threshold was not reached on the frozen held-out diagnostic rank grid; it is not an estimate of the next successful rank.

### 2. Exact residual rows remaining at ranks 8, 16, 32, and 64

| Rank | Gate | Up | Gate+up fallback rows | Down expert rows | Down aggregate rows | Aggregate precision |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 655,360 | 655,360 | 1,310,720 | 2,621,440 | Unavailable | Unavailable |
| 16 | 655,360 | 655,360 | 1,310,720 | 2,621,440 | Unavailable | Unavailable |
| 32 | 655,360 | 655,360 | 1,310,720 | 2,621,440 | Unavailable | Unavailable |
| 64 | 655,360 | 655,360 | 1,310,720 | 2,621,440 | Unavailable | Unavailable |

These ranks are a post-selection held-out diagnostic for the already validation-selected codec/basis. They were not used to change the operating point.

### 3. Repair-byte quantiles

| Level | Projection | N | p50 | p90 | p95 | p99 |
| --- | --- | --- | --- | --- | --- | --- |
| layer | all | 160 | 18.239 MiB | 18.239 MiB | 18.239 MiB | 18.239 MiB |
| projection_occurrence | down | 1280 | 788.312 KiB | 788.312 KiB | 788.312 KiB | 788.312 KiB |
| projection_occurrence | gate | 1280 | 773.125 KiB | 773.125 KiB | 773.125 KiB | 773.125 KiB |
| projection_occurrence | up | 1280 | 773.125 KiB | 773.125 KiB | 773.125 KiB | 773.125 KiB |
| selected_expert_occurrence | all | 1280 | 2.280 MiB | 2.280 MiB | 2.280 MiB | 2.280 MiB |
| token | all | 4 | 723.190 MiB | 723.489 MiB | 723.544 MiB | 723.588 MiB |

Repair bytes include declared metadata plus exact-row fallback. They do not convert host MACs or time into bytes.

### 4. Layers dominating fallback traffic

Hardest layer entries: L10 (2.52%), L12 (2.52%), L13 (2.52%), L14 (2.52%), L15 (2.52%).
Concentration: hardest 1 / 5 / 10 layers cause 2.52% / 12.61% / 25.22% of fallback bytes.

### 5. Experts dominating fallback traffic

Hardest layer/expert entries: L12/E1 (0.32%), L21/E95 (0.32%), L24/E1 (0.32%), L24/E20 (0.32%), L26/E160 (0.32%).
Concentration: hardest 1% / 5% / 10% cause 2.84% / 11.98% / 20.65% of fallback bytes.

### 6. Main source of sealing difficulty

The largest stored mean error-budget component is **residual tail**.
coefficient quantization/storage=0; residual tail=2.869; arithmetic uncertainty=4.293e-12; backend discrepancy=0.
Narrow-cell sensitivity is reported directly by the local-ULP deficit table above; backend discrepancy is a separately labelled empirical observation, not a universal analytical envelope.

### 7. Down aggregate versus expert sealing

Unavailable: routed down-aggregate evidence was not produced.

### 8. Codec choice after total traffic

Unavailable: at least two codecs were not completed at the selected validation configuration; no superiority claim is made.

### 9. Best basis-method traffic frontier

Validation selected `activation_pca`. Validation reductions: activation_pca=-0.47%; joint_greedy=-0.47%; random_control=-0.47%; residual_svd=-0.47%. The untouched test set was not searched for a replacement basis.

### 10. Metadata plus exact rows versus complete six-bit residual

It **does not beat** the complete residual in scenario `all_metadata_streamed_cold`: 2.825 GiB versus 2.812 GiB, reduction -0.45%. Whole-sequence bootstrap 95% interval=[-0.45%, -0.44%] (2000 replicates; screening-level).

### 11. Whole-projection or whole-expert fallback

The complete-residual comparator in `traffic_pareto.csv` is the sum of whole-projection six-bit residuals for the same occurrences. The selected result is not cheaper. Selected-expert occurrence quantiles are reported in question 3; a separate whole-expert decision is only claimed where the oracle table explicitly evaluated it.

### 12. CPU exact-output repair for hard rows

Unavailable for an economic conclusion: the completed oracle evidence does not contain measured CPU-action time for the hard rows. Host MACs/time are not silently converted into bytes.

### 13. Stability across sequences and prompt domains

The held-out sample contains 2 whole sequences. Confidence intervals are screening-level, so broad cross-domain stability is not established even if row counts are large.

### 14. Complete eventual resident design in 12 GiB VRAM

No component-complete recorded residency scenario fits 12 GiB.
all_metadata_streamed_cold=13.682 GiB (fits=False); measured_hot_expert_cache=13.700 GiB (fits=False); currently_prefetched_experts_only=13.682 GiB (fits=False); layer_shared_basis_resident_expert_coefficients_streamed=13.682 GiB (fits=False); layer_shared_basis_and_hot_expert_coefficients_resident=13.700 GiB (fits=False).

### 15. Components preventing a 12 GiB fit

In the smallest scenario (`all_metadata_streamed_cold`), the largest components are q8fp2_base_bytes=9.375 GiB, non_expert_backbone_bytes=2.494 GiB, scratch_bytes=1.500 GiB, kv_cache_bytes=320.000 MiB, radius_bytes=192.000 KiB, mask_index_bytes=52.500 KiB.

### 16. Results requiring post-upgrade repetition

Repeat callback-disabled/enabled equivalence, 64–256 held-out teacher-forced tokens with the same model SHA and sequence splits, activation-distribution comparison, selected Pareto points, all interval/fallback checks, coefficient kernels, exact-row repair kernels, PCIe transfer/overlap, end-to-end tokens/s, and the component-complete VRAM calculation. Exact commands are in `POST_UPGRADE_RECERTIFICATION.md`.

## Operational resource record

Peak process working set=6.117 GiB; peak committed virtual memory=6.389 GiB; minimum observed system available RAM=20.051 GiB; page faults=685,656,375.

Physical NVMe read bytes=Unavailable. Windows process I/O read counter=5.566 GiB; the latter is not asserted to equal physical disk traffic. All timing is `low_memory_nvme_experiment_timing`, not production throughput.

## Evidence availability

| Artifact | Rows | Status | SHA-256 |
| --- | --- | --- | --- |
| trace_coverage.csv | 8 | available | 4bd7834bd13e52dbb18fd21b1fd012049b4b3b39a45cbde4e813600845bf20e4 |
| backend_calibration.csv | 4 | available | 44df2d6843cb7acda3b1b07ccc09891db51b57d69a838581faed23438544f66d |
| instrumentation_equivalence.csv | 1 | available | e3acbcdf2ae9949e093e396e56b1610c2209e0d321da1e4b1e58037b5b86c04d |
| layer_rank_requirements.csv | 2400 | available | b7529dd187c82fa1435b3fb4684227a3911242a40d404b115d34aacbdfa1012d |
| row_sealing_by_rank.csv | 195516 | available | 8cbf6fcb84b41f181a815108082eb153f178702b90923ec5847d43a053db422f |
| complete_vector_sealing.csv | 14400 | available | 80a76aa74726ac07339ca42a85ee28370dad11c6f25472f10c43c5828501c947 |
| gate_up_joint_sealing.csv | 4800 | available | cc407d6e20f313629bdadd67e7c932a810abc262fa5daa28dbb824b9007cf120 |
| down_expert_sealing.csv | 65172 | available | 11838aec8b0a428d590709b9b79a09008e4b28ca8de2756680f5147fc7f6c5d2 |
| down_aggregate_sealing.csv | 0 | unavailable | 7045724ef0ca2f687ab08d64fd96f9c8b982206edff788dee86ee97ca814c7b1 |
| fallback_distribution.csv | 360 | available | 1f0b745567e26c4a8e5c6d47301aa26b9890c891e0a5840658e12e845dacfff8 |
| error_budget.csv | 14400 | available | 0591e727188c485f2bdfa135996db704640edc21bea7fc6338ed40b2e8b5edc7 |
| traffic_pareto.csv | 60 | available | b55ebdae1c447b880873d2e426a2324ce913f91d702062ec84730dda8e1d847c |
| codec_comparison.csv | 0 | unavailable | 5066d075fda11e06ba98dc308ab5021cb3e4a0b602917680b79c435f11e63660 |
| basis_comparison.csv | 360 | available | 4a9e039f37a35328b82ccf8bca7594ba2cd931f251183e7dbd5e209e9a93f4dc |
| precision_comparison.csv | 360 | available | 0847083e95561cb23aea2a1cba7731aaa56cd93c53a69a4dd03b1230539821c5 |
| hard_layers.csv | 7200 | available | 92334ae327ff73671afd7f49d3a663ff784b640481bdce5ad96e32d09697baac |
| hard_experts.csv | 146664 | available | 2f2e3ed08bf77632c5d29644055f894a40a862bd1d4fcb442c2eac5c69918877 |
| domain_generalisation.csv | 360 | available | 1ced357450ca2d663bfcf7d47f3a28a821532d708aabcb8d6d1248650b4d2eb6 |
| expert_balanced_results.csv | 180 | available | 8a1d5a0278c12fdb260de717515c0179818fae6f177244b949738417a9315f44 |
| oracle_actions.csv | 230400 | available | 65eef3ce61f06b42e23afde4f0b0205d822cf96b18c3cbfa991edb37e8b7b2aa |
| memory_footprint.csv | 5 | available | d6e298ca8708066b7fc9f4146036b8c01a5d4cb8251a98e0e6a7ce07d4ebdc5f |
| nvme_io.csv | 146664 | available | 6883fbe5b17aa7bde307fca9a6ea8c2a8ead6232213ccc558c49245224e0c2aa |
| resource_usage.csv | 5067 | available | 79986cae24d37ad4bf8df320bbe9c9ed1499b457c668377223337665f020ca98 |
| soundness_audit.csv | 733320 | available | f60f686dc9b26f46f07dfe2a309bdeee158e0a4fd3060ff5e5b560d4b6840423 |
| failure_reproductions.csv | 0 | unavailable | cd4f18fb6ee52a8c5adfb8afa7a5ef894b3e13a9bf228b8cef427225889d5ffe |
| configuration_grades.csv | 230400 | available | ac78bf9fc7dbb9b49ee69ec8b195b651f7723ccb2349fd00fe1c9842fe506db1 |
| ideal_vs_deployable.csv | 115200 | available | 6b7beb2b28dc977ce570e3fc776daf5524f015e538ac98b16601435a3d6fbd7a |
| seal_deficit_by_rank.csv | 2640 | available | 983daa9ddbc28f4b8f3bbb3ae9a5682c18b67eff4b647bfb5781f09844105653 |
| seal_deficit_overall_by_rank.csv | 84 | available | 515a9a0e5dda573ddd6b794317a15b6cd8b128894525a1424c8dfe05524884a8 |
| evidence_availability_supplemental.csv | 20 | available | 6d4f779d82bfc596613ed2dc2423895bd7acf49a5c508c5fdb2811776ce772e0 |
| traffic_distribution_summary.csv | 72 | available | 7d18ab6c842986b8b076891d581d2d0a1e038511f04d3ab7bea6ece5bf727738 |
| fallback_bytes_per_token.csv | 48 | available | 7ec6f6c4cd21dcee26f3bbb357ce610508c1c6dc9094e2200129d48403b12cc5 |

## Decision rationale

validation-selected held-out metadata plus fallback does not beat complete six-bit residual transfer

Rank-64 exact-coefficient ideal control: gate/up unsealed rows=1,293,446; fraction of rank-0 unsealed rows remaining=100.00%; ideal byte reduction=Unavailable.

ECONOMICALLY INEFFECTIVE

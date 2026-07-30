# Signed affine rank-geometry follow-up: decision report

## Outcome

The experiment found a real geometric opportunity but no economical,
deployable method. At validation rank 64, the median within-expert
Cauchy–Schwarz gap was **28.232×**, versus **2.20001×**
from cross-expert cancellation. Width-one blockwise geometry reduced the
median radius to **3.0970** and nominally cleared **14/32 tokens (43.75%)**, but
it is an offline oracle requiring all coordinate products/norms. Learned
right bases did not pass the expansion rule, and every tested shared affine
core cleared **0/32 tokens**. Consequently no new-method test evaluation was
authorized.

This is Grade A/B/B2 evidence only. There are **no Grade-C certificate rows**,
and no rigorous certification rate is reported as zero.

## Provenance and corpus

- Source commit: `330917c6e998a821d75c1943feef735595e513a5`
- Authoritative model SHA-256:
  `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`
- Genuine corpus: 16 independent sequences, 128 teacher-forced positions.
- Whole-sequence split: train 8/64, validation 4/32, test 4/32.
- Approximation scope: `final_selected_expert_down_only`; exact route, routing
  weights, gate/up, materialized SwiGLU input, shared expert, earlier layers,
  and target trajectory were held fixed.
- Baseline reproduction: all 10 required facts passed. Existing source Grade-A
  candidate agreement was 32/32 at every rank on validation and source test.
  Reproduced Grade-B clearance was 3/32 at ranks 0 and 64.
- New method training/selection did not open test tensors. Baseline
  attestation rechecked already-published source test/logit facts only.
- Final recursive isolation audit: source tree unchanged
  (`67e479…d93b2` before/after) and all repository files outside `WORK_DIR`
  unchanged (`5749a0…f126` before/after); added/removed/changed sets were empty.

## Gap decomposition

Validation rank 64, 64 candidate/competitor rows:

| quantity | p50 | p90 | interpretation |
|---|---:|---:|---|
| `G_cs` | 28.232 | 40.8892 | within-expert angle loss |
| `G_cancel` | 2.20001 | 8.75738 | expert cancellation |
| `G_total` | 61.6054 | 305.925 | combined linear gap |
| absolute curvature residual | 0.00419213 | 0.0172132 | continuous RMSNorm nonlinearity |
| absolute backend residual | 0.0126094 | 0.0326565 | continuous versus authoritative head |

The absolute within-expert cosine at rank 64 had p50 **0.031497**, p90
**0.078351**, p99 **0.119408**, and maximum **0.177731**. Thus the two vectors
were usually nearly orthogonal; angle loss is the principal cause. Median
absolute quantities were approximately `B_cs=6.2354`,
`A_expert=0.1863`, and `S_signed=0.08675`. Curvature and backend residuals
were two orders of magnitude smaller than the bound.

The exact-oracle ladder at rank 64 moved from global Cauchy
**11/64 pairs and 3/32 tokens**, to exact absolute expert scalars
**63/64 and 31/32**, exact signed aggregation **63/64 and 31/32**, continuous
suffix **63/64 and 31/32**, and authoritative margins **64/64 and 32/32**.
The large gain after Oracle 0 is compelling diagnostic evidence, but Oracles
1–4 require exact unavailable information and are not deployable.

The 2,000-replicate whole-sequence bootstrap (seed 20260730; four validation
sequences, screening-level) gave cluster-resampled median estimates:

- median within-expert gap 28.2320, 95% CI [26.5112, 31.0250];
- median cancellation gap 2.20001, [1.99907, 2.74795];
- median total geometry gap 61.6054, [53.5461, 82.0550].

The absolute backend residual uses a cluster-equal mean estimator:
0.01558, [0.01246, 0.01964]. Complete sequence clusters, rather than
individual experts or token/competitor rows, were resampled.

## Basis comparison

The validation-selected point remained activation PCA at rank 64:
**11/64 pair clearance (17.1875%)**, **3/32 token clearance (9.375%)**,
median bound **6.2974**, only **1.1889×** below the rank-0 median. Its
screening pair-clear 95% CI was **[0%, 37.5%]** and token-clear CI was
**[0%, 18.75%]**. It failed the predefined rank≤32 / 2×-reduction expansion
rule.

At each method's best median-bound row:

| basis | rank | pair clear | token clear | median bound |
|---|---:|---:|---:|---:|
| activation PCA | 64 | 17.19% | 9.38% | 6.2974 |
| residual SVD shared | 64 | 14.06% | 9.38% | 6.5987 |
| normalized dual PCA | 64 | 17.19% | 12.50% | 6.5878 |
| primal/dual α=0.25 | 64 | 17.19% | 12.50% | 6.4950 |
| primal/dual α=0.75 | 64 | 20.31% | 9.38% | 6.3864 |
| certificate greedy | 16 | 10.94% | 6.25% | 7.3453 |
| deterministic random | 64 | 14.06% | 9.38% | 6.5907 |

Small count differences did not meet the material-improvement rule. Exact
float64 coefficients were used for geometry. Lower-precision follow-up was
stopped because the exact geometry was not promising.

## Blockwise and signed refinement

Standard-coordinate rank-0 blockwise results:

| width | pair clear | token clear | median bound |
|---:|---:|---:|---:|
| 512 (global) | 10.94% | 9.38% | 7.4868 |
| 64 | 12.50% | 9.38% | 7.1303 |
| 16 | 15.63% | 9.38% | 6.1280 |
| 8 | 20.31% | 9.38% | 5.5611 |
| 4 | 26.56% | 15.63% | 4.8218 |
| 2 | 35.94% | 28.13% | 3.9807 |
| 1 | 51.56% | 43.75% | 3.0970 |

Width one reduced the per-pair median ratio to exact signed error from about
**75.11× to 38.75×**. Its pair-clear sequence-bootstrap CI was wide:
**51.56% [17.19%, 78.13%]**; token clearance was
**43.75% [12.5%, 68.75%]**. Returns did not diminish before width one; every
finer split helped, which is precisely why the method is expensive.

The signed width-16 refinement remained oracle-only. Pair clearance rose from
15.63% at zero exact blocks to 42.19% at 32, 54.69% at 64, 76.56% at 128,
and 98.44% at all 256 blocks. Most benefit therefore required substantial
exact scalar work and selection metadata.

## Signed affine core

No shared core worked. The least-bad selected point was activation-PCA
`r_x=4`, sensitivity-PCA `r_a=4`, 16 core generators:
**0/64 pairs and 0/32 tokens**, median total radius about **282.25**
(pair-table median 279.26), p90 462.77. Its median components were input
3.262, output 1.811, and bilinear cross-tail **272.022**; the unrepresented
bilinear tail dominated. Ranks up to 32×32/1,024 generators still cleared
zero. The sequence-clustered pair/token clearance intervals were both
**0% [0%, 0%]** because every validation sequence failed.

The intended affine-versus-coordinate-versus-global-L2 nonlinear propagation
comparison was not completed as a separate genuine mode. The available shared
affine-plus-Frobenius-tail result is dramatically looser than both the global
Cauchy radius and the offline width-one coordinate bound. Per-expert two-sided
SVD was not run: the learned-basis expansion stop rule failed before weights
were opened. These are unavailable results, not zero-valued measurements.

## Economics and repair

The complete modeled 4×4 shared-core layout (float32 storage model) is:
**69,248 static bytes** = 41,088 shared + 28,160 expert-specific. With shared
data resident and cold expert data streamed it uses **41,088 resident bytes,
1,032 logical bytes/token, and 164,088 MACs/token**. Timing and physical NVMe
traffic were not measured for this representation. Despite the small payload,
its 0% clearance forces exact fallback, so it is economically worse than
direct repair rather than an alternative to it.

Modeled direct repair for eight experts:

- exact six-bit residual scalar repair, two competitors: 6,291,456 logical
  bytes and 8,421,376 MACs;
- exact six-bit final-down projection: 6,291,456 bytes and 8,388,608 MACs;
- authoritative Q8 variants: 8,912,896 bytes with the same respective MAC
  counts.

A validation-only microbenchmark covered 16 frequent expert cases with zero
reproduction failures. Mean time was **49.610 ms/expert**: 48.973 ms source
residual reconstruction, 0.600 ms `R@x`, and 0.0368 ms for two margin dots;
eight experts model to **396.882 ms**. This is explicitly
`low_memory_nvme_experiment_timing` from non-authoritative Python float64 with
an uncontrolled mixed page cache. It is neither production timing nor a
physical-NVMe measurement.

## Direct answers to the 24 decision questions

1. **Within-expert Cauchy loss:** dominant; p50/p90 `G_cs` =
   28.232/40.8892.
2. **Cross-expert cancellation:** material but secondary; p50/p90 =
   2.20001/8.75738.
3. **Final RMSNorm nonlinearity:** small; absolute residual p50/p90 =
   0.00419213/0.0172132.
4. **Backend difference:** small relative to the radius; p50/p90 =
   0.0126094/0.0326565. It still blocks Grade C.
5. **Cauchy angle:** median absolute cosine 0.03150, p90 0.07835.
6. **Blockwise tightening:** yes, 2.059× median per-pair reduction at width
   one and 43.75% token clearance, but only as an offline oracle.
7. **Granularity:** no early plateau; gains continued through widths 4, 2,
   and 1.
8. **Residual SVD:** no; median 6.5987 versus activation PCA 6.2974.
9. **Dual PCA:** no robust win; 4/32 tokens but a looser median bound.
10. **Primal-dual PCA:** no material win; the best count changes failed the
    stop rule.
11. **Certificate greedy:** no; 2/32 tokens at rank 16, median 7.3453.
12. **Oracle dependence:** very high—31/32 exact-absolute tokens versus 3/32
    global-Cauchy tokens.
13. **Signed cancellation:** present (median 2.20×), but useful signed-block
    clearance required dozens to hundreds of exact blocks.
14. **Two-sided per-expert SVD:** not evaluated by the predeclared stop rule.
15. **Shared affine core:** no; it retained none of the useful oracle
    clearance.
16. **Affine versus intervals/L2:** a full three-mode nonlinear comparison
    was not measured; the implemented affine-plus-Frobenius tail was far
    looser than available L2/blockwise screens.
17. **Generator count:** none was sufficient; 16 through 1,024 all cleared
    0/32.
18. **Remaining uncertainty:** the bilinear perpendicular cross-tail,
    approximately 272 of 279 median radius at 4×4.
19. **Storage:** 69,248 static bytes, 41,088 resident and 1,032 streamed
    bytes/token in the selected streaming scenario; 164,088 MACs/token.
20. **Exact scalar versus affine:** affine metadata is smaller but clears
    nothing and therefore adds cost before exact repair; direct repair wins.
21. **Useful ≤32 point:** no deployable one. Width-one blockwise reaches
    43.75% only by offline full-coordinate geometry and misses the 50% gate.
22. **Frozen test generalization:** not measured; validation failed, so test
    remained closed.
23. **Grade-C investment:** not yet justified.
24. **Next step:** benchmark and engineer a CPU exact-repair relay first;
    collect more independent activations second. Do not build a large
    codebook or authoritative Grade-C suffix until a cheap representation
    preserves the blockwise oracle gain.

## Soundness and verdicts

All completed genuine screens reported **zero containment failures**:
gap decomposition, basis screen, blockwise screen, shared affine core, and the
repair reproduction audit. SVD/test/timing fields that were not measured are
labelled unavailable.

- **Gap source:** `WITHIN_EXPERT_CAUCHY_DOMINANT`
- **Basis learning:** `NO_USEFUL_IMPROVEMENT`
- **Signed affine method:** `INEFFECTIVE`
- **Grade-C investment:** `NOT_YET_JUSTIFIED`
- **Primary verdict:** `ECONOMICALLY INEFFECTIVE`

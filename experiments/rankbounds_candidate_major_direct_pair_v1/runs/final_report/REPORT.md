# Candidate-major direct-pair certificate report

Generated: `2026-08-01T10:03:17.499832+00:00`

## Outcome

Validation state: **complete**.
Primary verdict: **ECONOMICALLY_INEFFECTIVE**.
The test split is **CLOSED**.

No unavailable quantity is represented as numeric zero. Tables and plots for stages that were not run are marked explicitly.

## Authenticated scope

- WORK_DIR: `C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_candidate_major_direct_pair_v1`
- Source branch/commit: `agent/rankbounds-survivor-signed-certificate-v1` / `013917e61d733e1a2dbfd2603b1314a10a47d8a0`
- Model SHA-256 verified: `True` (`d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`)
- Upstream/scientific input integrity: `unchanged`
- Candidate-major proof input boundary verified: `True`

## Genuine coarse validation

- Positions: 32
- Candidate agreement: 0.96875
- Economically selected block width: 32
- Tightest measured block width: 1
- Conditional Grade-B2 rate: 0.0967742
- Unconditional Grade-B2 rate: 0.09375
- Survivor p50 / p95 / max: 7 / 196.15 / 1592
- Direct-pair L2 survivor p50 / p95 / max: 9 / 269.65 / 3532
- Genuine width-one survivor p50 / p95 / max: 1 / 11.6 / 44
- Selected coarse median / p95 logical bytes: 1.31112e+08 / 1.31112e+08
- Candidate-major records / norm values: 78430 / 64269934080
- Unique candidates / experts / candidate-expert keys: 31 / 107 / 253
- Construction elapsed seconds: 13881.1
- Continuation gate: True
- Width 32 is the selected validation-analysis operating point. It is not a frozen/test-authorized operating point; the construction-time `selected=False` table flag preserves that distinction.

## Signed survivor direct-D cascade

- State: complete
- Conditional / unconditional post-D certification: 1 / 0.96875
- Positions first certified at D4 / sparse / D6 / exact D: 26 / 0 / 2 / 0
- Exact-D fallback rate: 0.03125
- Unresolved after exact D among correct candidates: 0
- Median / p95 complete proof bytes: 1.31127e+08 / 1.31527e+08

## Top-two candidate proof

- State: blocked
- Target-in-top-two coverage: unavailable because rank-two refinement was blocked before completion
- Rank-two certificates (top-one corrections when sound): unavailable because rank-two refinement was blocked before completion
- Unconditional top-two certification: unavailable because rank-two refinement was blocked before completion
- Median / p95 combined bytes as recorded by the top-two run: unavailable because rank-two refinement was blocked before completion / unavailable because rank-two refinement was blocked before completion
- Completed rank-two vocabulary scan: True
- Exact survivors after the authenticated completed expert: 152220
- Minimum D4 page bytes / complete-repair ratio: 4987944960 / 559.632
- Blocker: rank2_survivor_refinement_exceeds_memory_and_repair_traffic
- No rank-two certificate was issued; top-two recovery and its post-hoc containment audit are unavailable.

## Economics, soundness, and gates

- Projected complete static bytes: 64594752802652160
- Projected 4-KiB pages / 64-KiB extents: 15770203320960 / 985637707560
- Containment failures: 0
- False certificates: 0
- Final validation gate: False
- Candidate-major geometry verdict: PROMISING
- Blockwise/width-one verdict: PROMISING
- Survivor direct-D verdict: PROMISING
- Top-two verdict: BLOCKED

## Evidence boundary

Grade A shadow agreement is not a certificate. Grade B diagnostics and oracles are not deployable certificates. Grade B2 requires strict, complete continuous full-vocabulary coverage. Grade C dynamic-Q8 certification is out of scope.

Equality remains unresolved, lowest-token-ID ties are preserved, and exact-D is the final mathematical fallback. Unresolved tokens remain uncertified.

## Direct answers to the predeclared report questions

1. Candidate-major D avoided unavailable hidden corrections: **True**.
2. Construction cost: 13881.1 seconds for 78430 candidate/expert/chunk records.
3. Expert-sum direct-pair L2 survivor p50/p95/max: 9/269.65/3532.
4. The complete block-width progression is in `blockwise_direct_pair.csv`; the selected width is 32 and tightest width is 1.
5. Genuine deployable width-one survivor p50/p95/max: 1/11.6/44.
6. The activation-contracted comparison remains Grade B only; see the width-one/oracle plot and baseline table. It is never used by a Grade-B2 proof path.
7. Holder results are reported only when a completed authenticated table exists; otherwise the table and plot remain explicitly not run.
8. The economically selected continuation width is 32.
9. Coarse survivor p50/p95/max: 7/196.15/1592.
10. Coarse certificates: 3 positions.
11. Positions first certifying at D4: 26.
12. Positions first certifying after sparse corrections: 0.
13. Positions first certifying at D6: 2.
14. Exact-D fallback rate / positions first certifying there: 0.03125 / 0.
15. Correct-candidate unresolved-after-exact-D rate: 0.
16. Median/p95 proof bytes: 1.31127e+08/1.31527e+08.
17. Modeled p95 survivor D6 refinement is below complete final-down repair: True (6455296 versus 8912896 bytes). The complete proof remains traffic-heavy because the coarse metadata scan is included separately.
18. Projected complete static database: 64594752802652160 bytes.
19. Top-two recovery is unavailable: the rank-two scan completed but refinement was blocked with 152220 authenticated survivors after one completed expert and at least 4987944960 D4 page bytes. No rank-two certificate was issued.
20. Containment failures: 0.
21. False certificates: 0.
22. Continuation gate: True.
23. Final validation gate: False.
24. Test opened: False; frozen result: not available (stage not run).
25. If genuine width one is strong but runtime-heavy, the next mathematical target is a one-sided nonnegative low-rank factorisation of `|D_e,d,j|`, not another hidden-side operator norm.

## Unrun or unavailable stages

- `holder_direct_pair.csv`
- `frozen_operating_point.csv`
- `test_results.csv`

## Reproduction

Run `scripts/generate_report.ps1` only after completed run summaries and table hashes are present. The reporter rejects declared hash mismatches and a concrete test result while test access is closed.

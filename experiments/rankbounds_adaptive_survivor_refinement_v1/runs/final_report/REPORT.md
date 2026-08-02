# Adaptive survivor refinement report

This experiment preserves the successful sound signed-D certificate while selecting work by complete proof traffic. The selected deployable validation path has **0 containment failures**, **0 false certificates**, and **100.000% conditional certification**. The frozen test-open claim was consumed, but the runner failed during source-module import before any test trace or position was materialized; no held-out statistic exists.

## Fixed-width cascades

| Starting width | Median complete traffic | P95 complete traffic | First clear D4 | First clear D6 |
|---:|---:|---:|---:|---:|
| 512 | 7,965,216 bytes (7.596 MiB) | 8,515,709 bytes (8.121 MiB) | 27 | 2 |
| 256 | 15,910,368 bytes (15.173 MiB) | 16,449,034 bytes (15.687 MiB) | 27 | 2 |
| 128 | 31,800,672 bytes (30.327 MiB) | 32,315,894 bytes (30.819 MiB) | 27 | 2 |
| 64 | 63,585,504 bytes (60.640 MiB) | 64,072,109 bytes (61.104 MiB) | 27 | 2 |
| 32 | 127,154,112 bytes (121.264 MiB) | 127,553,597 bytes (121.645 MiB) | 26 | 2 |

The selected coarse width is **512**. It was selected from complete cascade cost, not coarse survivor count. The selected refinement path is `H0:512->D4->D6->DEXACT` and its deployable action policy is `always_D4_immediately_H0`.

## Direct answers

1. The source width-32 cascade cost about 125 MiB because it streamed 128 float32 block norms per competitor across eight experts; the old accounting also charged 3,973,120 runtime-resident base-score bytes. The corrected contract removes that duplicate read.
2. Norm values dominate both widths. Width 512 needs one value per expert/competitor; width 32 needs sixteen. Shadow base scores, routing weights, activations, and candidate IDs are runtime resident.
3. The width-512 complete result is recorded in `fixed_width_cascade.csv`; it includes the full D4->D6->exact cascade, not a coarse-only projection.
4. Widths 256, 128, 64, and 32 were evaluated independently in the same table.
5. The selected median-minimizing complete path starts at width **512**.
6. Width **512** also minimizes fixed-width p95 logical traffic: **8,515,708.8 bytes**, versus 16,449,033.6 at width 256 and larger totals at every finer starting width.
7. Width 512 retained complete-vocabulary correctness through D4/D6; exact counts are in `fixed_width_direct_d.csv`.
8. D4 first-clear counts for every starting width are in the fixed-width table above.
9. D6 first-clear counts are in the same table.
10. Selected exact-D fallback was **3.125%**.
11. Hierarchical survivor-only refinement was evaluated and is **INEFFECTIVE** economically.
12. The best logical hierarchy was H2 (width 512 then survivor-only width 128): median 7,963,200 bytes, only 2,016 bytes (0.025%) below H0. In the hierarchy runner's internal `sum_of_page_rounded_expert_records` comparison proxy, H0 and H2 medians were 8,241,152 and 8,486,912 bytes respectively. Those proxy values compare refinement paths; they are not the selected address-level page-layout simulation reported in answers 18-19. No finer level earns its page cost.
13. Immediate D4 (H0) is preferred: its median logical cost is only 2,016 bytes above H2. Within that same hierarchy page-charge proxy, H0 is 245,760 bytes lower at the median and 8,239,513.6 bytes lower at p95. The separately simulated selected H0 expert-major layout is 8,273,920 bytes at the median and 16,012,083.2 bytes at p95. Adaptive `predeclared_survivor_le8` saved only 1,216 median logical bytes and worsened p95 logical traffic by 400,265.6 bytes, so the action-policy verdict is **NO_MATERIAL_GAIN**.
14. The offline minimum-byte result is diagnostic Grade B and is confined to `oracle_action_policy.csv`.
15. H0 deployable-policy regret versus the offline minimum-byte path is median **2,080 bytes (0.002 MiB)** and p95 **158,566 bytes (0.151 MiB)**; its whole-sequence-cluster interval is in `confidence_intervals.csv`.
16. Float16-upward had zero decoded underestimates in its genuine width-512 pilot; full-validation selection remains conservative unless a complete encoded rerun exists.
17. Best zero-survivor-inflation pilot encoding: **FLOAT16_UPWARD**.
18. Selected address-level page-layout simulation: **expert_major_random_rows_cascade** with expert-major coarse streams. It uses authenticated survivor/stage membership and concrete stream offsets, headers, record sizes, page crossings, and page unions; it is a simulation, not a physical full-database read benchmark. Route-bundle alternatives remain explicitly labelled projections unless constructed.
19. Final logical median traffic: **7,965,216 bytes (7.596 MiB)**; logical p95: **8,515,709 bytes (8.121 MiB)**. The authenticated address-level page-layout simulation gives median **8,273,920 bytes (7.891 MiB)** and p95 **16,012,083 bytes (15.270 MiB)**. These are the selected page-traffic headline values; the 8,241,152-byte H0 figure in answer 12 belongs only to the hierarchy runner's independent-record page-charge proxy.
20. Research traffic gate (16 MiB median / 64 MiB p95): **PASS**.
21. Median / complete Q8 ratio: **0.8937x**; below Q8: **True**.
22. Median / complete six-bit residual ratio: **1.2660x**; below six-bit: **False**.
23. One-sided upper factorisation: One-token deployable rank-1 pilot: 111 survivors versus 72 raw, 3,973,184 bytes (3.789 MiB) factor traffic, and zero elementwise domination failures. It was not selected for full validation.
24. Its verified one-token pilot had no elementwise underestimation, but it is not credited with full-validation survivor or traffic savings.
25. Containment failures: **0**.
26. False certificates: **0**.
27. Validation research gate: **PASS**.
28. Test status: **BLOCKED_PRE_PAYLOAD_IMPORT**. The one-shot claim was consumed and the runner exited with code 1 because a bare `progressive_direct_d` import resolved to the WORK_DIR module instead of the authenticated source module. Zero test positions were evaluated, and the guard was not reset or bypassed.
29. The remaining bottleneck is the cache-cold complete-vocabulary norm stream; random survivor rows are secondary after packed route/competitor bundling.
30. The most fruitful next experiment is a complete-validation FLOAT16_UPWARD width-512 database and unchanged signed D cascade. Its one-token pilot halved coarse payload with no survivor increase; only if that full rerun remains too costly should an elementwise-dominating upper factor be expanded.

## Gates and verdicts

- Fixed-width cascade: **PROMISING**
- Hierarchical refinement: **INEFFECTIVE**
- Compact norm encoding: **MARGINAL** (one-token validation pilot only)
- Page layout: **MODEST_SAVING**
- Action policy: **NO_MATERIAL_GAIN**
- Upper nonnegative factor: **INEFFECTIVE** (rank one matched compact-uint16 traffic while increasing one-token survivors from 72 to 111)
- Mathematical verdict: **PROMISING**
- Economic verdict: **BELOW_COMPLETE_Q8**
- Primary verdict: **PROMISING**

## Frozen held-out attempt

The validation research gate passed and the selected operating point was frozen before test authorization. The operational ledger records one test-open claim. The child runner then failed while importing its adapted source cascade, before trace discovery, trace loading, or proof execution. This is an implementation blocker, not a negative held-out result: candidate proofs attempted `0`, test positions evaluated `0`, and no held-out metric is reported. The consumed one-shot guard was preserved.

The proof does not reconstruct hidden/KV state and does not certify authoritative dynamic-Q8 execution. It certifies only the declared continuous final-selected-routed-expert-down contract.

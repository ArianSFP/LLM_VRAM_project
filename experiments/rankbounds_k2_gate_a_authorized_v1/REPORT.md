# K=2 Gate-A-authorized experiment report

Status: **STOPPED FAIL-CLOSED AT CACHE-FORWARD ALIGNMENT**.

The authenticated one-token replay passed Gate A0 and the pre-frozen Gate A1. The dedicated F0/F1/F2 artifact then failed its pre-frozen F1-to-F2 current-cache-row envelopes. Gate A2, the genuine oracle factory, Grade B1, and four-position capture were therefore not run. No RunPod compute was started, and held-out data remained closed.

The favourable geometry below is strictly `PRE_GATE_A_DIAGNOSTIC`; it is not scientific, Grade B, Grade B1, a certificate, or deployable evidence.

## Direct answers

1. **Did Gate A0 pass?** Yes: 30/30 exact checks, 10/10 negative controls rejected, and 2/2 route audits passed.

2. **Were route IDs, route weights, selected slots and x_down associated correctly?** Yes. Complete route tuples remained associated. Layer 39's captured `[250, 248, 9, 246, 1, 92, 75, 241]` versus continuous `[250, 9, 248, 246, 1, 92, 75, 241]` order difference was a harmless permutation after tuple canonicalization; no weight, slot, `x_down`, or down-output became misassociated.

3. **What Gate-A1 envelopes were frozen?** Twenty operation-specific analytical or controlled-fixture classes were frozen in `gate_a1_threshold_contract.csv`, SHA-256 `bcc0e8b06d6227224561950ce9b75f6dd5afdca756b1a7af1cc2ce2e37e8e944`. The cache-conversion class used relative-L2 `0.004`, normalized-RMS `0.003`, maximum-scaled-error `0.004`, and absolute floor `0.0009765625`. Historical run-07 observations did not select or modify them.

4. **Did every negative semantic control fail?** Yes. Gate A0 rejected all 10 structural controls, and Gate A1 rejected every predeclared numerical negative control.

5. **Did the genuine replay pass Gate A1?** Yes: 67/67 boundaries passed, with zero failed boundaries. This is Grade A alignment only. The later, distinct cache-forward materiality gate failed.

6. **How much discrepancy came solely from current-row FP16 rounding?** F0-F1 maximum absolute differences were `0.0037543143499867426` for K and `0.0014425461596800915` for V. The candidate/competitor margin changed by `5.8580651693063146e-05` (F0 `2.0349301567681977`; F1 `2.0349887374198907`), well below the pre-frozen `0.02034988737419891` materiality limit, and its sign was preserved.

7. **How much remained after matching cache semantics?** F1-F2 current-row K had max-absolute `0.05224609375`, relative-L2 `0.008723574790466012`, normalized-RMS `0.008723574790466013`. V had max-absolute `0.024169921875`, relative-L2 `0.0035804062146543793`, normalized-RMS `0.0035804062146543793`. The remaining margin difference was `-0.01708569495315615` (F2 `2.052074432373047`). All other F1-F2 replay boundaries passed, but these two failures make the cache gate fail.

8. **Did Gate A2 pass with thresholds enabled?** Unavailable: A2 was not run because cache alignment failed.

9. **How many genuine VJP directions and coordinates were tested?** Zero under enabled A2. The inherited 12-record sealed diagnostic was authenticated only as a disabled-threshold baseline and was not promoted.

10. **What were the worst VJP errors and operations?** Unavailable under enabled A2.

11. **What did the pre-Gate-A K=2 diagnostic show?** For candidate 11 versus pinned competitor 1528, margin `2.0349301567682083`, layer-38 contribution `-0.030147880530825764`, layer-39 contribution `-0.05781904039421715`, and signed sum `-0.08796692092504291`. All 32 incomplete-vocabulary competitors nominally cleared at D4, D6, and exact directional stages. This is debugging evidence only.

12. **Was the genuine K=2 factory authenticated?** No scientific factory token was created. The hardened implementation and controlled tests exist, but prerequisite authentication correctly blocked record access.

13. **What were layer-38 and layer-39 signed contributions?** Scientifically unavailable. The pre-Gate-A diagnostic values were `-0.030147880530825764` and `-0.05781904039421715`.

14. **Did the layers cancel or reinforce?** In the pre-Gate-A diagnostic they reinforced; cancellation ratio `1.0`.

15. **What fraction cleared at D4?** Scientifically unavailable. Diagnostic-only top-32 clearance was `32/32`.

16. **What additional fraction cleared at D6?** Scientifically unavailable. Diagnostic-only additional clearance was zero because D4 had already nominally cleared all 32.

17. **Was exact directional fallback required?** Scientifically unavailable. It was not required for diagnostic-only top-32 nominal clearance.

18. **What was the proof/six-bit ratio?** Scientifically unavailable. Diagnostic-only top-32 D4 was `0.010742078225929505` and D6 was `0.015950358577895327`.

19. **What was the proof/Q8 ratio?** Scientifically unavailable. Diagnostic-only top-32 D4 was `0.007582720588235294` and D6 was `0.011259191176470588`.

20. **Which layer dominated traffic and uncertainty?** Scientifically unavailable. The diagnostic codec traffic was symmetric; layer 39 had the larger absolute signed contribution.

21. **Which refinement order was cheapest?** Diagnostic-only `L38_D4_to_L39_D4`, `135168` bytes and `262144` MACs. It never issued a proof decision.

22. **Did the one-token geometry justify four-position capture?** No. Geometry was favourable diagnostically, but the cache stop rule blocked Grade B1 and therefore blocked capture.

23. **What did four positions show?** Unavailable; none were captured.

24. **Did the K=2 go/no-go gate pass?** Not evaluated.

25. **Were there reconstruction or authentication failures?** The pre-gate diagnostic had zero reconstruction, authentication, and nonfinite failures. The cache measurement authenticated successfully but failed two numerical envelopes.

26. **Were scientific quantities unavailable?** Yes: A2, the factory, Grade B1, scientific D4/D6 clearance, scientific traffic, calibration, and go/no-go results.

27. **Was held-out data opened?** No.

28. **What is the single most fruitful next experiment?** Start a new version on a new independent non-held-out token, with an a-priori current-cache-row envelope that composes Q8_0 projection arithmetic and FP16 write/read conversion from source semantics and controlled fixtures. Do not regrade this already-viewed token under a revised rule.

## Why the cache gate failed

F1 matches the empirical FP16 cache storage contract but its current K/V values originate in the continuous dequantized-Q8 projection. F2 includes the backend's Q8 projection arithmetic before the FP16 write. The frozen cache mapping assigned these rows only the narrower conversion envelope. The resulting K/V errors are compatible with an omitted upstream operation class, but changing that contract after viewing this token would violate the a-priori rule. The honest outcome is failure, not threshold widening.

## Verdict

The decisive scientific question remains unanswered. Early signed D4/D6 geometry is extremely traffic-efficient on this one genuine trajectory, but it cannot be promoted because the continuous F0 cache forward was not authorized against F2 under the frozen contract. Do not launch larger capture or basis training from this result.

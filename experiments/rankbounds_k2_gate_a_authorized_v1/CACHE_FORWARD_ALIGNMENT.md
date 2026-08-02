# Cache-forward alignment

Decision: **FAIL** under the pre-frozen contract. Evidence grade: `GRADE A` measurement only. Sequence count: 1. Candidate/competitor count: 1. Complete vocabulary: no. Held-out: closed.

| Quantity | Result |
|---|---:|
| F0 margin | 2.0349301567681977 |
| F1 margin | 2.0349887374198907 |
| F2 margin | 2.052074432373047 |
| F0-F1 margin effect | -5.8580651693063146e-05 |
| F1-F2 remaining margin effect | -0.01708569495315615 |
| K F1-F2 max absolute | 0.05224609375 |
| K F1-F2 relative L2 | 0.008723574790466012 |
| K F1-F2 normalized RMS | 0.008723574790466013 |
| V F1-F2 max absolute | 0.024169921875 |
| V F1-F2 relative L2 | 0.0035804062146543793 |
| V F1-F2 normalized RMS | 0.0035804062146543793 |

F0-F1 passed every envelope and isolated current-row FP16 rounding. F1-F2 failed only the current K/V cache-row envelopes; all downstream boundaries passed. The frozen row mapping covered cache conversion but not the upstream Q8 projection arithmetic present in F2. The mapping is not changed after observation.

The retained Linux harness and local Windows rebuild had the same 411-role/type inventory and 289 exact-required field hashes. Eighty explicitly enumerated derived arithmetic leaves differed bytewise; no tolerance was used to authenticate inputs. All model, trace, route, cache, and structural leaves remained exact.

The VJP remains defined only for F0. No derivative through the literal FP16 cast and no straight-through estimator are claimed.

# Protocol limitations audit

This audit records requested scientific scope that is not completed by the current genuine-validation driver. These entries are `not_evaluated`; they are not negative measurements, zero-valued substitutes, or certificate evidence. They cannot support a validation freeze or opening the test split.

| ID | Uncompleted scope | Current implementation boundary | Consequence |
|---|---|---|---|
| L1 | Full A–F factorisation comparison and conditional rank 64 | `src/genuine_validation.py` currently evaluates ranks 0–32 and two bases: output-head randomized range and a uniform true-T column range. Folded-correction SVD, route-frequency weighting, margin weighting, minimax greedy, candidate-specific bases, and rank 64 are not evaluated. | No claim is permitted about the best requested factor construction or rank 64. |
| L2 | Direct-pair/blockwise/width-one full-vocabulary screen before the continuation gate | The complete coarse scan uses the hidden-side P/F operator enclosure. Direct-pair metadata is constructed only for survivors after that screen and only if the operator gate passes. | The requested deployable direct-pair full-vocabulary geometry and its continuation gate remain unmeasured. |
| L3 | Complete residual-bound library | The genuine pilot uses block widths 128 and 1, Hölder p in {1,2,infinity}, and fixed Young alpha=1. Intermediate block widths, fractional Hölder exponents, and trained metric dictionaries are not evaluated. | No comparative metric/Hölder verdict is supported. |
| L4 | Upper-NMF, signed-NMF, one-sided covers, and top-2/4/8 certification | Controlled implementations exist, but genuine validation rows explicitly report these paths as not run. | Their certificate rates, traffic, and multi-candidate recovery are unavailable. |
| L5 | Independent baseline recomputation | Baseline facts are authenticated by hashes and reread from prior aggregate artifacts; the old computations are not independently rerun from genuine activations in this workspace. | The baseline is an authenticated reproduction record, not an independent numerical rerun. |

Until these items are completed or explicitly waived in a later work package, the conservative experiment-level classification is incomplete scientific scope with the test closed.

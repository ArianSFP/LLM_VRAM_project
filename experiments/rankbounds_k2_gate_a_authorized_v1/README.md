# K=2 Gate-A-authorized signed down-residual geometry

This isolated experiment evaluated whether signed D4/D6 directional information for selected down residuals in layers 38 and 39 could be much smaller than the two-layer six-bit residual while preserving nominal margins.

The source branch resolved to `fcf0b706247e6b8937b57bd8d117ddf7c4916a54`; the prior tested checkpoint was `ae5a9b045c56b1c15688aa7bb64c6414aa2582fa`; the final frozen implementation is `d0306f47f59d28eed14b5f1f265c88a66007f87d`.

Outcome: Gate A0 and Gate A1 passed, but the dedicated cache-forward alignment failed its pre-frozen F1-to-F2 current-K/V envelopes. Gate A2 and Grade B1 were not run. A favourable one-token `PRE_GATE_A_DIAGNOSTIC` remains debugging evidence only. No RunPod compute was started and held-out data remained closed.

See `REPORT.md` for the 28 direct answers and `NEXT_EXPERIMENT.md` for the only recommended continuation.

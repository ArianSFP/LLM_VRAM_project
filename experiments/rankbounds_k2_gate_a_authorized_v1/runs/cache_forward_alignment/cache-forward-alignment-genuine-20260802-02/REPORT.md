# Cache-forward alignment

Decision: `fail`. F0−F1 isolates current-row FP16 rounding; F1−F2 is the remaining empirical-backend discrepancy.

F0 margin: 2.0349301567681977. F1 margin: 2.0349887374198907. F2 margin: 2.0520744323730469.

Current-row rounding changed the selected margin by 5.8580651693063146e-05; the pre-frozen limit was 0.020349887374198909.

The VJP is the derivative of F0 only. No derivative through the literal FP16 cast and no straight-through estimator are claimed.

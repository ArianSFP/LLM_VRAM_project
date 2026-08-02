# Cache-forward alignment

Status: `not_evaluated`.

The artifact will compare F0 (continuous current K/V), F1 (current K/V rounded to FP16 under the captured cache-write contract), and F2 (captured backend). The VJP is the derivative of F0 only; no derivative through a literal cast and no straight-through estimator is permitted.

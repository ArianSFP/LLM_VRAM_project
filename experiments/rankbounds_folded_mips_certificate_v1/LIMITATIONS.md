# Limitations

- The target is continuous dequantized-Q8 Grade B2, not authoritative
  dynamic-Q8 Grade C.
- Validation contains 32 positions in four whole-sequence clusters; confidence
  intervals are screening-level.
- Candidate-specific databases built on demand emulate a complete static
  database but do not measure its construction cost.
- Randomized bases do not provide certified singular values.
- Search indices are skipped when the mathematical screen fails the declared
  50% conditional-certification stop rule.
- No CPU repair relay, speculative verifier, MTP prefetch, GPU runtime, PCIe
  scheduler, or production throughput model is included.


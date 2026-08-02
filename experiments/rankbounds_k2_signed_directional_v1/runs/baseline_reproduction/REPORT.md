# Baseline authentication report

This stage authenticated immutable completed artifacts; it did not rerun the long final-down or complete-final-MoE experiments. The source experiment head is `39206f5afaf96474f6edb5bbb7c2bc831c4e88ac` and its scientific parent is `f957a5f78faa1cf66cfbec487daf4590e0b1956b`.

The FLOAT16_UPWARD width-512 screen plus D4/D6/exact-D cascade retained 31/32 correct shadow candidates and certified 31/31 correct candidates. Median/p95 logical proof traffic was 3,992,880/4,546,435.2 bytes, with zero containment failures and zero false certificates. The authenticated six-bit and Q8 final-down baselines were 6,291,520 and 8,912,896 bytes.

The complete-final-MoE candidate agreements were 31/32 down-only, 30/32 up-only, 1/32 gate-only, 0/32 gate+up, and 0/32 gate+up+down. Its validation gate failed. The selected sound method was coordinate intervals, the binary64 folded-G pass dominated traffic, and no signed gate/up affine-generator proof was executed.

Existing traces cover only layer 39: layers 0–38 and downstream margin VJPs are unavailable. Fresh held-out access remains NOT_AUTHORIZED, with zero scientific held-out positions evaluated.

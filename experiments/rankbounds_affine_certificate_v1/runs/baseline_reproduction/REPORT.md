# Independent baseline reproduction

The frozen baseline is reproduced exactly. Sixteen independent sequences contain 128 committed positions, split 8/4/4 sequences (64/32/32 positions) by whole sequence. Every raw F32 logit vector was rescanned under the pinned lowest-token-ID tie convention.

Validation and test candidate agreement is 32/32 at every rank 0, 2, 4, 8, 16, 32, and 64. The Grade-B validation top-2 nominal oracle clears both competitor rows for 3/32 tokens at rank 0 and 3/32 at rank 64. At rank 64, mean nominal bound is 6.11917621523182, mean shadow margin is 3.91682396476881, median bound/actual-linear is 62.333944083919, and mean omitted-tail share is 99.9885877071%.

The approximation scope is selected experts' final-layer down projections only; the captured target route, weights, gate/up, materialised SwiGLU/down inputs, shared branch, and remaining target trajectory are fixed. This is not a whole-shadow experiment.

No Grade-C rows and no CPU repair-relay measurements exist. Grade B is a nominal local directional diagnostic, not a certificate.

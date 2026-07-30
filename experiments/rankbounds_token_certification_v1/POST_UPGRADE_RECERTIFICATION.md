# Post-upgrade recertification

Evidence grade E is intentionally unavailable until the upgraded production
machine and production kernels are measured. Reuse of the present numerical
rates without this procedure is prohibited.

1. Rehash the unmodified GGUF and both immutable upstream experiments.
2. Record CPU, GPU, RAM, VRAM, storage, OS, drivers, compiler, llama.cpp
   commit, executable hash, kernel-dispatch identity, MXCSR/FP control state,
   and FTZ/DAZ policy.
3. Rebuild instrumentation in an isolated directory and require
   callback-enabled versus callback-disabled equality.
4. Capture a fresh one-token smoke trace, then fresh train/validation/test
   shards with the same whole-sequence isolation.
5. Re-run source Q8 reconstruction and bit/ULP comparisons for gate, up, down,
   RMSNorm, unembedding, routing, and routed aggregation.
6. Re-derive or revalidate every arithmetic envelope against the production
   operation order. Never transplant an empirical maximum as a proof.
7. Freeze basis, coefficient precision, competitor K, and action policy on
   training/validation only; then open the new test split.
8. Re-run all soundness tests. Required counts are zero for false
   certificates, margin-containment failures, router disagreements,
   vocabulary-tail escapes, split leakage, callback mismatches, resume
   mismatches, and state-certificate conflation.
9. Measure physical NVMe traffic with an OS/device counter rather than
   inferring it from process logical reads.
10. Measure certificate latency, CPU verification, overlap, authoritative
    state catch-up, PCIe bytes, and end-to-end authoritative throughput.
11. Report separately CPU work avoided and CPU work merely hidden.
12. Assign `production_backend_validated` only to rows satisfying every item
    above; retain earlier rows under their original evidence grades.

The upgrade decision should be based on held-out unconditional certification,
zero false certificates, first-certification rank, complete metadata/repair
bytes, certificate-before-CPU fraction, and authoritative-state latency—not
on hidden-state row sealing.

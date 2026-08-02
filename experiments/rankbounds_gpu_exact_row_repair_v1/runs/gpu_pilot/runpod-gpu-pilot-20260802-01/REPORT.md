# Runpod CUDA pilot

This retrieved run authenticated successfully against the prepared NPZ SHA-256
`5c3e2b036fa27640dd96060a7429fb0d0493dbbd9a22973228d61836075d2b82`,
the expected source/model/trace identities, and the complete table/mask
geometry. Before this report update, `summary.json`, `provenance.json`, and
`logs/stdout.log` were byte-identical at SHA-256
`30243603883b45dd0148ec0bf033fc725d307d6819703ba235ffd168dc7102b4`;
stderr was empty. The 120 ambiguity rows, 30 timing rows, 20 fallback rows,
and six saved ambiguity masks are complete and internally consistent.

The pilot ran on an NVIDIA A100-SXM4-80GB (CC 8.0), CUDA 12.8, PyTorch
2.8.0+cu128, driver 580.159.03. Recorded CPU and NumPy expert-matrix arithmetic
flags are false: expert dots, route aggregation, diagnostic bounds, cell
tests, compaction, and continuous fallback ran on CUDA.

Observed device diagnostics:

- complete post-authentication device interval: 0.990021 s;
- H2D: 295.670409 ms for 18,055,232 uploaded source bytes;
- scale decode: 2.320576 ms;
- dense two-layer continuous-Q8 fallback: 26.949280 ms;
- 30 logical stage compute-plus-cell measurements: 208.393441 ms total,
  p50 3.459936 ms, p95 4.198888 ms, maximum 106.199392 ms;
- compaction: 7.270912 ms total, p50 0.094256 ms, p95 0.112965 ms,
  maximum 4.501056 ms;
- 20 sparse continuous-Q8 fallback calls: 9.845440 ms total, p50 0.483488
  ms, p95 0.504952 ms, maximum 0.653760 ms.

The maximum is the first R0/B512 measurement and includes cold-start effects;
there was no warm-up. PyTorch issued multiple kernels per logical stage,
occupancy was not measured, and D4/D6 DMA was not simulated. None of these
numbers is a production-throughput result.

Every layer/location/block-width observation remained at ambiguity fraction
1.0 through D6. Each layer/width therefore repaired all 2,048 rows, reading
8,912,896 logical complete-Q8 bytes. Relative to the nominal GPU continuous
target, containment failures, false seals, sparse fallback mismatches, and
mixed-vector mismatches were all zero. This is Grade-A diagnostic evidence,
not a certificate: CUDA float64 reductions plus one final `nextafter` are not
directed, so `directed_bound_validated=false`.

The decisive backend check failed for this continuous arithmetic construction:
32,767/32,768 expert words, 4,096/4,096 aggregate words, and 4,096/4,096 hidden
words differed from the captured Q8_0-by-Q8_0 backend. The zero mixed-vector
mismatch count is only against the GPU's own continuous target. Accordingly,
this pilot does not implement authoritative sparse-Q8 repair and does not
support Grade C or production GPU-only deployment.

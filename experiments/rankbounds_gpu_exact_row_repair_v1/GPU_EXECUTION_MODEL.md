# GPU execution model

Status: intended-runtime contract plus one authenticated bounded CUDA
diagnostic. The CUDA run is not a directed-rounding proof, an authoritative
backend-row implementation, an occupancy measurement, or a production-
throughput result.

## Executed A100 diagnostic

Run `runpod-gpu-pilot-20260802-01` executed the two authenticated smoke layers
(38 and 39) on an NVIDIA A100-SXM4-80GB (compute capability 8.0), CUDA 12.8,
PyTorch 2.8.0+cu128, and driver 580.159.03. The retrieved summary,
provenance, and stdout payloads were byte-identical before this documentation
update (SHA-256
`30243603883b45dd0148ec0bf033fc725d307d6819703ba235ffd168dc7102b4`).
They name the authenticated input NPZ SHA-256
`5c3e2b036fa27640dd96060a7429fb0d0493dbbd9a22973228d61836075d2b82`,
the expected model SHA, source commit, and trace SHA. Stderr was empty. All six
saved B32/B1 R0/D4/D6 masks were boolean `[2,2048]` arrays with all 4,096
layer-row pairs still ambiguous.

The diagnostic kept expert arithmetic on CUDA; its recorded CPU and NumPy
expert-matrix-arithmetic flags are both false. It measured:

- pinned/nonblocking H2D: 295.670409 ms for 18,055,232 source bytes;
- scale decode: 2.320576 ms;
- dense complete-Q8 *continuous* reference for both layers: 26.949280 ms;
- 30 logical stage measurements: 208.393441 ms total for stage compute plus
  cell tests, with p50 3.459936 ms, p95 4.198888 ms, and maximum 106.199392
  ms;
- mask compaction across those 30 stages: 7.270912 ms total, p50 0.094256
  ms, p95 0.112965 ms, maximum 4.501056 ms;
- 20 per-layer sparse continuous-Q8 fallback calls: 9.845440 ms total, p50
  0.483488 ms, p95 0.504952 ms, maximum 0.653760 ms.

The 106.199392 ms maximum is the first timed R0/B512 logical stage and includes
cold-start effects; the prototype performed no timing warm-up. The recorded
device-run interval after package authentication was 0.990021 seconds. These
are PyTorch multi-kernel diagnostic timings, not one-launch kernel timings or
production latency. Occupancy was not measured, and complete source codes
were already resident, so D4/D6 sparse DMA was not simulated.

Every A/H result at R0, D4, and D6 remained ambiguous for every tested block
width. Consequently every layer/width performed 2,048 complete-row fallbacks
(8,912,896 logical Q8 bytes per layer). Against the GPU's own nominal
continuous construction there were zero recorded containment failures, zero
false seals, zero sparse-fallback mismatches, and zero mixed-vector
mismatches. `directed_bound_validated` is nevertheless false: ordinary CUDA
float64 reductions plus one final `nextafter` do not establish outward
containment.

Most importantly, the continuous CUDA construction is not the pinned
Q8_0-by-Q8_0 backend operation. It differed from captured backend words in
32,767/32,768 expert coordinates, 4,096/4,096 routed-aggregate coordinates,
and 4,096/4,096 hidden coordinates. Thus the observed zero mixed-vector
mismatches apply only to its nominal continuous target. This run does not
implement or validate authoritative K5/K6 and cannot be promoted to Grade C.
The 53 consolidated measured rows in `artifacts/tables/gpu_kernel_results.csv`
are explicitly Grade A, non-production, and
`directed_bound_validated=false`.

## Device ownership

The GPU owns the resident P2 DOWN matrices and Q8 scale bits, low-bit matvecs,
interval arithmetic, cell tests, mask compaction, D4/D6 signed row products,
authoritative Q8 fallback row products, routed reduction, `z` addition, target
store, and repaired scatter.

The CPU may translate compacted row IDs to immutable file offsets, manage the
page cache, gather opaque row bytes into pinned buffers, issue asynchronous
DMA, submit kernels, and receive counters/masks. It may not evaluate an expert
dot, basis/rank matvec, residual matvec, routed aggregate, hidden-state repair,
or authoritative output. NVMe/RAM stores static residual rows and pages only.

`src/gpu_execution_model.py` expresses this as a machine-auditable call graph.
Its current no-CPU-matmul audit passes the contract, but that is not proof that
future implementation code obeys it; deployment call-graph/static analysis is
a blocking test.

## Layer sequence

```text
K1 low-bit DOWN (all 8 experts)
  -> K2 R0 bound + exact cell test
  -> K3 stable ambiguity compaction
  -> optional D4 DMA -> K4 D4 signed refinement -> K2 -> K3
  -> optional D6 DMA -> K4 D6 signed refinement -> K2 -> K3
  -> optional final-band DMA -> K5 authoritative sparse Q8 rows
  -> K6 ordered routing + z add + target store + mixed scatter
  -> next layer consumes only the complete mixed vector
```

There is one cooperative launch per layer/stage, never one launch per row.
Empty survivor sets skip their following DMA/kernel stage. All eight selected
experts are processed cooperatively in captured route order.

## Kernels

K1 consumes exact float32 `x[8,512]`, resident P2 symbols, and resident
binary16 weight scales. It must also reproduce the pinned dynamic-Q8_0
activation quantizer (including max selection, ties, scale bits, and code
saturation) and retain those activation codes/scales for K5. It produces
`[8,2048]` low-bit expert outputs. Geometry is 8,388,608 coefficient products
per layer, in addition to activation quantization.

K2 consumes current centres, upward residual row norms, activation block norms,
routing weights, arithmetic envelopes, and target-cell metadata. For block
width `B`, R0 has `8 * 2048 * (512/B)` norm product/sum terms and 2,048 cell
tests. It writes outward endpoints, slack, and seal predicates.

K3 builds a 2,048-bit mask and stable authoritative-order survivor list with a
device prefix scan. Only the count or scheduling mask may return to the host.

K4 consumes one packed two-bit band for every survivor and all eight experts.
It reconstructs signed centre increments, evaluates sparse row products on the
GPU, performs ordered route reduction, updates centres, and leaves only the
unseen band tail in the radius. D4 and D6 use separate layer-scoped launches.

K5 receives the final band, reconstructs the original int8 weight codes from
resident P2 and retained D4/D6 bands, and runs the pinned authoritative
Q8_0-by-Q8_0 row-dot operation against K1's retained authoritative activation
codes/scales. It must not consume unquantized `x`, or implement a separately
rounded base dot plus residual dot. Missing/corrupt rows or a mismatching
activation-quantizer contract fail closed.

K6 reduces selected experts in captured order, applies `z` in the pinned
residual-add order, converts to the pinned stored dtype, merges sealed and
repaired coordinates exactly once, and emits the complete hidden vector plus
audit counters.

## Data placement

Resident GPU data: P2 codes, original Q8 weight scale bits, selected float32
`x`, its pinned dynamic-Q8_0 activation codes/scales, routing weights/order,
`z`, rounding-cell rules, chosen upward norm metadata, centres, radii, masks,
and cached refinement bands for current survivors.

Streamed data: D4/D6/final two-bit rows, stage descriptors, and optional exact
block rows. Host staging buffers are pinned; DMA uses 128-byte records and is
accounted at logical, requested, 4-KiB-page, and 64-KiB-extent levels.

## Synchronization

GPU events chain arithmetic kernels without materializing expert values on the
host. K3 may expose only a count/mask needed for page scheduling. Each DMA
records an event consumed by K4/K5. The next layer waits for K6 completion.
No exact hidden state may be injected between layers except the sealed/repaired
merge itself.

## Proof-of-concept gate

Gate A and the CPU pinned-row audit passed, and the bounded diagnostic above
was executed. A production K1-K6 implementation remains blocked because the
offline survivor traffic was ineffective, the CUDA bounds were not directed,
and the CUDA fallback did not reproduce backend stored words. No occupancy or
production throughput conclusion is authorized. Any future paid run expected
to exceed two hours still requires the separate command/session/hardware/cost
approval requested by the experiment brief.

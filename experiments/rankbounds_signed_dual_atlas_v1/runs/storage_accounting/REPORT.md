# Deterministic storage projection

This run projects static construction and caller-declared runtime page traffic.
It does not measure NVMe bandwidth, latency, cache behavior, or token
certification. The 1/3/7 GB/s sequential-write rates are decimal planning
assumptions.

## Selected exact results

- Complete T, 4-bit planning layout: 260383387648 bytes
  (0.23681731149554 TiB), with
  74 projected pages/token under the
  stated top-8 access assumption.
- Complete T, binary64 lower/upper endpoints:
  781148172288 bytes
  (0.71045012399554 TiB).
- Complete direct D, K=128, binary64 lower/upper endpoints:
  99986965790720 bytes
  (90.937615633011 TiB).

## Scope safeguards

- Model SHA is pinned in every row.
- The trace-manifest SHA is a provenance anchor only; no trace data was opened.
- Observed-I/O columns are empty and labelled `not_measured_projection_only`.
- Atlas and tree sizes are parameter placeholders, not measured or
  validation-selected designs.
- Tree construction MACs remain blank because the tree-training algorithm is
  unspecified.

# Limitations

- Gate A passes locally under a contract frozen before evaluation, but the
  chronology is self-attested inside an uncommitted work directory rather than
  externally timestamped preregistration.
- Genuine row-sealing covers one token and layers 38 and 39 only. It must not be
  described as an all-layer or language-distribution result.
- K=2 continuity is blocked: layer-39 `x_down` was loaded from the trace rather
  than recomputed by forwarding the repaired layer-38 hidden vector.
- The exact sparse-Q8 CPU helper reproduces the captured CPU backend, but it is
  an offline reference. No deployable GPU authoritative Q8xQ8 row kernel or
  directed-bound kernel has passed Grade C.
- The 6,291,520-byte six-bit and 8,912,896-byte Q8 layer values are exact format
  and geometry derivations, not measured I/O or latency.
- Page/extent calculations use a concrete aggregate-coordinate layout and
  genuine masks, but remain a traffic model rather than measured DMA.
- Aggregate-coordinate and route bundles can duplicate static data. Their
  storage must be measured before selection.
- The A100 PyTorch CUDA pilot ran, but is numerical instrumentation rather than
  a directed-rounding certificate or production single-launch benchmark. Its
  nominal continuous Q8 output does not match captured backend words.
- Norm encoding byte counts do not authorize an encoding. Every decoded value
  must pass a no-underestimate audit against the float64 reference.
- The optional activation-codebook stage was not run because D4/D6 reduced no
  ambiguity or row traffic; its trigger condition was not met.
- `config/frozen_operating_point.json` is explicitly `NOT_FROZEN`; held-out data
  remains unopened.
- The 128-position legacy trace and held-out split were not promoted or opened.
- Repository-wide before/after isolation fails closed because a concurrent
  sibling experiment added/changed tracked files. The four declared source
  trees and the local/remote model and trace pass their separate after-hashes.

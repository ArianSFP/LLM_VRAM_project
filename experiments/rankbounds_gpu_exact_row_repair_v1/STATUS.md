# Status

- state: `available scope and Grade-A Runpod pilot complete; global repository isolation failed closed on concurrent sibling changes`
- source branch: `agent/rankbounds-k2-signed-directional-v1`
- resolved source commit: `fcf0b706247e6b8937b57bd8d117ddf7c4916a54`
- experiment branch ref: `agent/rankbounds-gpu-exact-row-repair-v1`
- model SHA-256: `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59` (`PASS`)
- Gate A: `PASS` under the frozen, locally self-attested a-priori contract
- cache-forward alignment: `PASS`, 7/7 boundaries
- trace authentication: `PASS`; one genuine token with complete local DOWN data at layers 38 and 39
- layer-39 Gate-B continuous smoke: `PASS`; 2,048/2,048 rows accounted for, zero containment failures, exact continuous mixed vector after fallback
- K=2 hidden-state continuity: `BLOCKED`; layer 39 was independently replayed from its trace input rather than forward-executed from the repaired layer-38 vector
- best screening point: `B512:float16_upward`
- R0 / routed aggregate / post-residual / D4 / D6 ambiguity: `1.0 / 1.0 / 1.0 / 1.0 / 1.0`
- exact fallback: `2,048 rows/layer`; zero-repair layer rate `0/2`
- best logical traffic: `6,348,880 bytes/layer`, `1.009117x` complete six-bit residual and `0.712325x` complete Q8 DOWN
- best physical 4-KiB-page traffic: `6,352,896 bytes/layer`
- containment failures / continuous false seals / mixed-vector mismatches: `0 / 0 / 0`
- local two-layer method verdict: `INEFFECTIVE`
- all-layer scientific verdict: `BLOCKED`; no authenticated all-layer row-repair trace was available and expansion was stopped by the negative smoke geometry
- codebooks: `NOT RUN`; conditional trigger was not met
- held-out opened: `false`
- GPU pilot: `COMPLETE_DIAGNOSTIC` on NVIDIA A100-SXM4-80GB at the restored endpoint; 0.990 s process elapsed, zero nominal-continuous mixed mismatches, and no CPU/NumPy expert matrix arithmetic
- GPU pilot limitation: `not directed`; nominal continuous Q8 differs from captured backend at 32,767/32,768 expert coordinates and 4,096/4,096 aggregate/hidden coordinates
- intended GPU-only Grade C: `BLOCKED` until a deployable directed-bound/D4/D6/sparse-Q8 GPU implementation reproduces the backend contract
- protected source/model/trace after-hashes: `PASS`; unchanged
- tracked repository outside WORK_DIR: `BLOCKING FAILURE`; concurrent changes are confined to `experiments/rankbounds_k2_gate_a_authorized_v1`

The latest deterministic suite passes (`71 passed`). The
2,000 whole-sequence bootstrap rows use the required seed, but with only one
authenticated sequence their intervals are degenerate and are not population
confidence intervals.

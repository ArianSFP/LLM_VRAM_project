# Storage Pareto

The authenticated geometry projection is complete. It uses the fully verified
36,903,140,320-byte model, 40 layers, 256 experts per layer, and binary16
storage. For rank `r`, `R^T B` contains, per expert:

- gate: `2048 r` coefficients;
- up: `2048 r` coefficients;
- down: `512 r` coefficients.

Across every layer and expert this is `40 * 256 * 4608 * r` coefficients.
Layer/projection basis matrices, 64-byte record headers, 32-byte checksums, and
16-byte indices are accounted separately.

| Rank | Complete gate/up/down database |
|---:|---:|
| 8 | 760,394,880 bytes (0.708 GiB) |
| 16 | 1,517,335,680 bytes (1.413 GiB) |
| 32 | 3,031,217,280 bytes (2.823 GiB) |
| 64 | 6,058,980,480 bytes (5.643 GiB) |
| 128 | 12,114,506,880 bytes (11.282 GiB) |
| 256 | 24,225,559,680 bytes (22.562 GiB) |

Thus even rank 256 fits inside a 1x-Q8-model extra-storage budget (34.369
GiB). This is capacity arithmetic, not a measured Pareto frontier. The corpus
has no captured downstream adjoints and no routed-MoE activations for layers
0--38, so bases and landmarks were not trained. Runtime proof traffic,
certification gain, build rate, and bytes saved per static GiB are unavailable,
not zero. The 1x, 3x, 10x, 30x, and 100x rows therefore remain labelled
`capacity_only_not_pareto_evidence`.

See `runs/storage_budget_sweep/tables/storage_budget_pareto.csv` and
`expert_projection_storage.csv` for the authenticated accounting.

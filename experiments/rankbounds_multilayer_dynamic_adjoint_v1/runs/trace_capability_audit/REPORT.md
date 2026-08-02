# Trace capability report

All 12 train/validation sequence shards have complete eight-position coverage for the final-layer router, selected experts and weights, gate/up input and outputs, materialised SwiGLU/down input, selected down outputs, routed aggregate, final residual state, final normalisation, and full logits. The capture contains the final block residual input and attention output, but not a separately identified internal normalised attention/GDN input; that item is marked partial.

No routed-MoE activations exist for layers 0–38. Consequently the corpus supports Stage A and final-layer Stage B/local K=1 diagnostics, but not genuine K>=2 suffix scaling, adjoint training, or all-layer containment audits. Trace expansion is required.

# Suffix Scaling

The existing authenticated corpus is final-layer-only. It captures routed-MoE
forward activations and exact full-vocabulary logits at layer 39, but no
downstream VJPs/adjoints and no routed-MoE activations for layers 0--38.

Consequently:

- the K=1 final-down primitive is available and is evaluated by Stage A;
- the K=1 complete-MoE scope has the required forward activations, but still
  requires the executed Stage-B nonlinear certificate;
- an exact-activation K=1 local oracle has the static final-head adjoint
  `G_d-G_j`, but remains deferred until the Stage-B gate is decided;
- exact-activation K>=2 is blocked by missing multilayer activations;
- deployable K>=2 down-only and complete-MoE suffixes are blocked by missing
  bound-audit states and operation graphs;
- dynamic-adjoint basis and landmark training is blocked by missing genuine
  adjoints.

Controlled implementations are present for PCA and certificate-greedy bases,
`R^T B` folding, landmark decomposition, affine generators, certified L2
tails, RMSNorm boxes/balls, standard softmax/value boxes, strict router top-k,
and complete-vocabulary survivor scans. They are not silently promoted to
genuine numeric suffix evidence. GDN and uncaptured attention internals fail
closed.

All unavailable scientific statistics are emitted as `unavailable_*`, never
numeric zero. The relevant capability tables are under
`runs/exact_activation_oracle`, `runs/down_only_suffix`, and
`runs/complete_moe_suffix`.

# Storage-budget capacity sweep

The R^T B storage arithmetic is authenticated to the fully hashed model and
verified 40-layer/256-expert geometry. At rank 256, all gate/up/down expert
projections plus layer-specific bases require 24,225,559,680
logical bytes (22.562 GiB), so
the geometry-only database fits inside one additional Q8-model-sized budget.

This is not a measured storage/runtime Pareto result. The trace audit found no
captured adjoints and no expert activations for layers 0--38; basis training,
validation proof traffic, certification benefit, and build time are therefore
unavailable rather than reported as zero.

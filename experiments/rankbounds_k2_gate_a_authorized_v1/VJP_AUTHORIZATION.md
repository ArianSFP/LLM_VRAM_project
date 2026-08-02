# VJP authorization

Status: `not_run_blocked_by_cache_forward_alignment`.

Gate A2 did not execute. Therefore there are zero enabled-threshold genuine directions and coordinates, no worst-error result, and no authorized nominal downstream adjoint. The frozen thresholds remain 5e-10 maximum absolute error for manual versus PyTorch, 5e-7 maximum relative error for random directions, and 5e-6 maximum relative error for sampled coordinates. None was loosened.

The implementation now binds A2 to the exact runtime F0 harness measured by cache alignment and pins BLAS/OpenMP thread counts to one. That hardening passed deterministic tests but cannot override the failed cache prerequisite.

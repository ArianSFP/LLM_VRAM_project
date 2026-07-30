# Capture-wrapper changes for the Q8 arithmetic contract

Keep all completed legacy captures and their capture maps immutable. Add a
separate capture variant with these changes:

1. Use
   `build/llama-ranktrace-q8-contract/bin/llama-ranktrace.exe`.
2. Pin executable SHA-256 to
   `27218c497631d0db9c9cb40b1137a5689f6c0330182bcdc340cd8ce31065e978`.
3. Pass `--threads 1 --enforce-q8-avx2-contract` to every backend invocation,
   including both sides of callback equivalence.
4. Do not pass `--skip-model-hash`.
5. Reuse the approved tensor capture map unchanged; the derivative does not
   change graph names, tensor matching, callback ordering, or trace payload
   schema.
6. Require the following manifest fields before accepting a shard:

```text
q8_avx2_arithmetic_contract.contract_id
  == llama.cpp-0e4a036-q8_0xq8_0-avx2-fma-rne-single-thread-v1
q8_avx2_arithmetic_contract.requested == true
q8_avx2_arithmetic_contract.status == enforced_and_verified
q8_avx2_arithmetic_contract.grade_c_projection_arithmetic_ready == true
q8_avx2_arithmetic_contract.single_thread_execution == true
q8_avx2_arithmetic_contract.source_commit
  == 0e4a0362239713ea95a6864a17a8de4b0ad90d62
q8_avx2_arithmetic_contract.cpu_repack_disabled_at_build == true
q8_avx2_arithmetic_contract.floating_point_environment.supported == true
q8_avx2_arithmetic_contract.floating_point_environment.verified_initially
  == true
q8_avx2_arithmetic_contract.floating_point_environment.verified_at_completion
  == true
q8_avx2_arithmetic_contract.floating_point_environment.rounding_control_bits
  == 0
q8_avx2_arithmetic_contract.floating_point_environment.flush_to_zero == false
q8_avx2_arithmetic_contract.floating_point_environment.denormals_are_zero
  == false
```

The manifest deliberately records
`runtime_kernel_identifier_observed=false`. Dispatch authentication is the
pinned type-trait/source audit plus the `GGML_CPU_REPACK=OFF` build
precondition. Treat this as projection-local readiness, not a complete
final-token backend contract.


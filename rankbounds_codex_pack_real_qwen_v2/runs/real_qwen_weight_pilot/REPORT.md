# Rank-Bound Qwen3.6 Q8 Report

## Scope and evidence

This run uses the authoritative local Qwen3.6-35B-A3B Q8_0 GGUF from its source codes and binary16 block scales. Synthetic data appears only in correctness tests; no synthetic sealing rate is reported as a Qwen result.

**Activation-dependent scientific stages are blocked:** no genuine activation/reference trace and no locally installed trace-capable llama.cpp build for this exact GGUF

Accordingly, T03-T15, T17, and T19 plus activation-dependent parts of T16/T20 remain header-only. No values were imputed.

Primary codec selected from real-weight T02 evidence: `high2_centered`. This is a weight-residual choice only; real-trace sealing/traffic evidence is still required before a production choice.

## T00 — Environment and provenance

| run_id | model_path | model_sha256 | model_bytes | gguf_version | gpu | gpu_vram_bytes | cpu | ram_bytes | arithmetic_contract | target_rounding_dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_qwen_weight_20260729T115924Z | C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf | d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59 | 36903140320 | 3 | NVIDIA GeForce RTX 3060 | 12884901888 | AMD64 Family 23 Model 8 Stepping 2, AuthenticAMD | 34300231680 | q8_0_binary16_scale_int8_codes_float64_matvec | float32 |

## T01 — Real routed Q8 tensor inventory

| projection | quant_type | expert_matrices | layers | experts_per_layer | output_dim | input_dim | encoded_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| down | Q8_0 | 10240 | 40 | 256 | 2048 | 512 | 11408506880 |
| gate | Q8_0 | 10240 | 40 | 256 | 512 | 2048 | 11408506880 |
| up | Q8_0 | 10240 | 40 | 256 | 512 | 2048 | 11408506880 |

## T02 — Q8FP2 reconstruction and residuals

| codec | real_matrices | real_weights | dequant_mismatches | max_reconstruction_error | mean_abs_residual | rms_residual | max_abs_residual | residual_encoded_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| high2_centered | 96 | 100663296 | 0 | 0 | 0.00312356 | 0.00378566 | 0.126892 | 75497472 |
| four_level_exact_residual | 96 | 100663296 | 0 | 0 | 0.00312647 | 0.00379052 | 0.128906 | 75497472 |
| high2_trunc | 96 | 100663296 | 0 | 0 | 0.00563089 | 0.00703817 | 0.253784 | 75497472 |

## T03 — Trace coverage

_Unavailable: zero rows._

## T04 — Offline/backend agreement

_Unavailable: zero rows._

## T06 — Core unresolved fractions

_Unavailable: zero rows._

## T07 — First-seal waterfall

_Unavailable: zero rows._

## T08 — Complete-vector/layer sealing

_Unavailable: zero rows._

## T11 — Error budget

_Unavailable: zero rows._

## T13 — Selector regret

_Unavailable: zero rows._

## T15 — Traffic and PCIe model

_Unavailable: zero rows._

## T16 — Compute and measured timing

| stage | projection | cumulative_rank | coefficient_precision | macs | scalar_ops | bytes_read_vram | bytes_read_host | kernel_or_call_count | cpu_ms_measured | gpu_ms_measured | h2d_ms_measured | sync_ms_measured | samples | timing_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_q8_decomposition_validation | gate_up_down_subset | 0 | 0 | 0 | 301989888 | 0 | 106954752 | 96 | 21025.6 |  |  |  | 96 | measured_cpu_weight_validation_not_inference |

## T18 — Memory footprint

| location | component | bytes | mib | gib | resident_or_streamed | scales_with_layers | scales_with_experts | scales_with_context | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| candidate_accelerator | Q8FP2 routed base (high2_centered) | 10066329600 | 9600 | 9.375 | resident | True | True | False | Derived exact packed 2-bit prefixes plus original Q8_0 scales. |
| host_or_storage | exact routed residual payload (high2_centered) | 24159191040 | 23040 | 22.5 | streamed | True | True | False | Derived packed low-six-bit symbols; per-row transfers depend on traces. |
| host_mmap | authoritative routed Q8_0 tensors | 34225520640 | 32640 | 31.875 | resident_or_mapped | True | True | False | Measured from GGUF tensor descriptors. |
| storage | complete authoritative GGUF | 36903140320 | 35193.6 | 34.3687 | resident_or_mapped | True | True | False | Measured file size including non-expert backbone and metadata. |

T18 is partial: it measures/derives the authoritative GGUF and routed base/residual storage only. Basis trees, root coefficients, previews, metadata ring buffers, activation traces, and evaluation temporaries are unavailable until the real-trace stage is integrated.

## T19 — Throughput projection

_Unavailable: zero rows._

## T20 — Soundness audit

| check | projection | codec | method | rank | precision | cases | failures | worst_violation | status | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q8_reconstruction | gate_up_down_real_subset | high2_trunc | exhaustive_code_domain_plus_real_q8_experts | 0 | source_q8_0 | 100663552 | 0 | 0 | pass | All 256 signed code values plus configured real expert matrices; applies exact source binary16 scales. |
| q8_reconstruction | gate_up_down_real_subset | high2_centered | exhaustive_code_domain_plus_real_q8_experts | 0 | source_q8_0 | 100663552 | 0 | 0 | pass | All 256 signed code values plus configured real expert matrices; applies exact source binary16 scales. |
| q8_reconstruction | gate_up_down_real_subset | four_level_exact_residual | exhaustive_code_domain_plus_real_q8_experts | 0 | source_q8_0 | 100663552 | 0 | 0 | pass | All 256 signed code values plus configured real expert matrices; applies exact source binary16 scales. |
| interval_contains_reference | controlled_synthetic_unit | not_applicable | float64_mathematical_reference | 0_4_8_12 | 8 | 672 | 0 | 0 | pass | Correctness-only deterministic synthetic audit; not Qwen science. |
| sealed_value_equals_reference | controlled_synthetic_unit | not_applicable | float64_mathematical_reference | 0_4_8_12 | 8 | 40 | 0 | 0 | pass | Correctness-only deterministic synthetic audit; not Qwen science. |
| fallback_equals_reference | controlled_synthetic_unit | not_applicable | float64_mathematical_reference | 0_4_8_12 | 8 | 672 | 0 | 0 | pass | Correctness-only deterministic synthetic audit; not Qwen science. |
| orthogonality | controlled_synthetic_unit | not_applicable | float64_mathematical_reference | 0_4_8_12 | 8 | 3456 | 0 | 0 | pass | Correctness-only deterministic synthetic audit; not Qwen science. |
| nonfinite_values | controlled_synthetic_unit | not_applicable | float64_mathematical_reference | 0_4_8_12 | 8 | 2688 | 0 | 0 | pass | Correctness-only deterministic synthetic audit; not Qwen science. |
| aggregate_interval_contains_reference | controlled_synthetic_unit | not_applicable | routed_weighted_interval | not_applicable | float64 | 352 | 0 | 0 | pass | Correctness-only deterministic synthetic audit; not Qwen science. |
| rounding_midpoint_cases | controlled_synthetic_unit | not_applicable | ieee_rne_cell_boundaries | not_applicable | float16_float32 | 20 | 0 | 0 | pass | Explicit ties-to-even open/closed midpoint checks. |
| nontrivial_true_seal | controlled_synthetic_unit | not_applicable | full_rank_nonzero_residual_correction | 8 | 32 | 8 | 0 | 0 | pass | Positive true-seal cases with nonzero rank correction and exactly representable metadata. |
| fallback_mixed_mask | controlled_synthetic_unit | not_applicable | sealed_plus_unresolved_row_merge | 0 | 8 | 2 | 0 | 0 | pass | One sealed row plus one exact residual-row fallback; checks merge semantics and no correction double-count. |

## Table availability

| table_id | row_count | availability | evidence_kind | units |
| --- | --- | --- | --- | --- |
| T00 | 1 | available | measured | {"gpu_vram_bytes":"bytes","measured_h2d_gbps":"GB/s","model_bytes":"bytes","ram_bytes":"bytes"} |
| T01 | 30720 | available | measured_from_GGUF | {"bits_per_weight":"bits/weight","encoded_bytes":"bytes","file_offset":"bytes"} |
| T02 | 288 | available | measured_real_weights | {"base_encoded_bytes":"bytes","residual_encoded_bytes":"bytes"} |
| T03 | 0 | unavailable | unavailable | {"expert_coverage_fraction":"fraction [0,1]","finite_fraction":"fraction [0,1]"} |
| T04 | 0 | unavailable | unavailable | {"exact_match_fraction":"fraction [0,1]","ulp_p50":"ULP","ulp_p90":"ULP","ulp_p99":"ULP"} |
| T05 | 0 | unavailable | unavailable | {"coefficient_precision":"bits","cumulative_rank":"rank"} |
| T06 | 0 | unavailable | unavailable | {"coefficient_precision":"bits","complete_vector_seal_fraction":"fraction [0,1]","cumulative_rank":"rank","unresolved_fraction":"fraction [0,1]"} |
| T07 | 0 | unavailable | unavailable | {"cumulative_fraction":"fraction [0,1]"} |
| T08 | 0 | unavailable | unavailable | {"coefficient_precision":"bits","cumulative_rank":"rank"} |
| T09 | 0 | unavailable | unavailable | {"complete_vector_seal_fraction":"fraction [0,1]","fallback_bytes_per_occurrence":"bytes/occurrence","first_seal_rank_p50":"rank","first_seal_rank_p90":"rank","mean_radius_ulps":"ULP","metadata_bytes_per_occurrence":"bytes/occurrence","p90_radius_ulps":"ULP","total_bytes_per_occurrence":"bytes/occurrence"} |
| T10 | 0 | unavailable | unavailable | {"fallback_bytes_per_occurrence":"bytes/occurrence","first_seal_rank_p50":"rank","hard_case_fraction":"fraction [0,1]","routing_share":"fraction [0,1]"} |
| T11 | 0 | unavailable | unavailable | {"arithmetic_share":"fraction [0,1]","coeff_share":"fraction [0,1]","coefficient_precision":"bits","cumulative_rank":"rank","tail_share":"fraction [0,1]"} |
| T12 | 0 | unavailable | unavailable | {"cumulative_rank":"rank","occupancy_fraction":"fraction [0,1]"} |
| T13 | 0 | unavailable | unavailable | {"byte_regret_fraction":"fraction [0,1]","exact_path_match_fraction":"fraction [0,1]","oracle_bytes":"bytes","p50_regret_bytes":"bytes","p90_regret_bytes":"bytes","selected_bytes":"bytes"} |
| T14 | 0 | unavailable | unavailable | {"coefficient_precision":"bits","cumulative_rank":"rank","fallback_bytes_mean":"bytes","fallback_bytes_p90":"bytes","zero_fallback_occurrence_fraction":"fraction [0,1]"} |
| T15 | 0 | unavailable | unavailable | {"assumed_overlap_ms":"ms","basis_bytes":"bytes","blocking_ms_20gbps":"ms","blocking_ms_50gbps":"ms","blocking_ms_60gbps":"ms","coefficient_bytes":"bytes","coefficient_precision":"bits","cumulative_rank":"rank","exact_row_bytes":"bytes","preview_bytes":"bytes","radius_bytes":"bytes","serialized_ms_20gbps":"ms","serialized_ms_50gbps":"ms","serialized_ms_60gbps":"ms","total_bytes":"bytes"} |
| T16 | 1 | available | partial_measured_weight_validation | {"bytes_read_host":"bytes","bytes_read_vram":"bytes","coefficient_precision":"bits","cpu_ms_measured":"ms","cumulative_rank":"rank","gpu_ms_measured":"ms","h2d_ms_measured":"ms","macs":"MACs","scalar_ops":"operations","sync_ms_measured":"ms"} |
| T17 | 0 | unavailable | unavailable | {"actual_cost_bytes_equivalent":"bytes-equivalent","bytes_saved_vs_exact_rows":"bytes","bytes_saved_vs_next_rank":"bytes","oracle_action_match_fraction":"fraction [0,1]","predicted_cost_bytes_equivalent":"bytes-equivalent","selection_fraction":"fraction [0,1]"} |
| T18 | 4 | available | partial_measured_and_derived_weight_memory | {"bytes":"bytes","gib":"GiB","mib":"MiB"} |
| T19 | 0 | unavailable | unavailable | {"compute_ms":"ms","exact_row_compute_ms":"ms","h2d_blocking_ms":"ms","h2d_total_ms":"ms","other_ms":"ms","pcie_gbps":"GB/s","projected_tokens_per_second":"tokens/s","rank_eval_ms":"ms","selector_ms":"ms","total_ms":"ms"} |
| T20 | 12 | available | partial_real_weight_and_controlled_unit_soundness | {"precision":"bits","rank":"rank"} |
| T21 | 0 | unavailable | unavailable | {"fallback_bytes":"bytes","precision":"bits","radius_ulps":"ULP","rank":"rank"} |
| T22 | 0 | unavailable | unavailable | {"complete_vector_seal_fraction":"fraction [0,1]","precision":"bits","rank":"rank","total_bytes_per_occurrence":"bytes/occurrence","unresolved_fraction":"fraction [0,1]"} |

## Interpretation limit

T00-T02 establish authentic model provenance, tensor geometry, source Q8_0 access, and exact Q8FP2 reconstruction. They do not establish any of u_g, u_u, u_d^expert, or u_d^aggregate. Those statistics require genuine held-out Qwen traces and backend agreement evidence.

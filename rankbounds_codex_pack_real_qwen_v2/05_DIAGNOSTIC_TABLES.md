# Mandatory Diagnostic Tables

Every table must be emitted as CSV under `tables/` and summarized in `REPORT.md`. Include row counts, units, and whether values are measured, derived, or modeled.

## Tier 0 — Reproducibility and correctness

### T00 — Environment and input provenance

File: `T00_environment.csv`

Columns:

```text
run_id, git_commit, llama_cpp_commit, model_path, model_sha256,
model_bytes, gguf_version, gpu, gpu_vram_bytes, driver, cuda,
cpu, ram_bytes, os, python, numpy, torch, pcie_link_width,
pcie_link_generation, measured_h2d_gbps, arithmetic_contract,
target_rounding_dtype, seed
```

### T01 — Real Q8 tensor inventory

File: `T01_tensor_inventory.csv`

Columns:

```text
layer, expert, projection, tensor_name, output_dim, input_dim,
quant_type, block_size, scale_dtype, encoded_bytes, bits_per_weight,
file_offset, layout, transposed, load_status
```

Add an aggregate Markdown table by projection and quantization type.

### T02 — Q8FP2 decomposition validation

File: `T02_base_residual_validation.csv`

Columns:

```text
codec, layer, expert, projection, weights, source_quant_type,
base_encoded_bytes, residual_encoded_bytes, exact_code_reconstruction,
dequant_mismatch_count, max_abs_reconstruction_error,
mean_abs_residual, rms_residual, max_abs_residual,
row_norm_p50, row_norm_p90, row_norm_p99
```

Any mismatch is a blocking failure.

### T03 — Trace coverage and representativeness

File: `T03_trace_coverage.csv`

Columns:

```text
split, prompt_domain, sequences, committed_tokens, token_layer_records,
expert_occurrences, distinct_experts, expert_coverage_fraction,
context_min, context_median, context_max, finite_fraction,
gate_refs_present, up_refs_present, swiglu_refs_present,
down_refs_present, aggregate_refs_present
```

Also report occurrence-weighted expert usage and expert-balanced coverage.

### T04 — Offline-versus-backend reference validation

File: `T04_reference_validation.csv`

Columns:

```text
layer, projection, samples, exact_match_fraction, max_ulp,
ulp_p50, ulp_p90, ulp_p99, max_abs_error, max_rel_error,
chosen_arithmetic_envelope, envelope_violations
```

## Tier 1 — Rank-bound scientific diagnostics

### T05 — Basis geometry and energy capture

File: `T05_basis_quality.csv`

Columns:

```text
method, layer, projection, tree_node, cumulative_rank,
coefficient_precision, orthogonality_error_max,
activation_energy_captured_mean, activation_energy_captured_p10,
residual_energy_captured_mean, residual_energy_captured_p10,
x_perp_ratio_p50, x_perp_ratio_p90,
rho_ratio_p50, rho_ratio_p90,
bound_radius_ratio_p50, bound_radius_ratio_p90
```

### T06 — Core unresolved fractions

File: `T06_unresolved_by_rank_precision.csv`

Columns:

```text
split, method, selector, codec, projection_metric, cumulative_rank,
coefficient_precision, rows_total, rows_sealed, unresolved_fraction,
ci95_low, ci95_high, complete_vector_seal_fraction,
unresolved_rows_per_occurrence_p50,
unresolved_rows_per_occurrence_p90,
unresolved_rows_per_occurrence_p99
```

`projection_metric` must contain:

```text
gate
up
down_expert
down_aggregate
```

This is the primary table for:

\[
u_g,\quad u_u,\quad u_d^{\mathrm{expert}},\quad u_d^{\mathrm{aggregate}}.
\]

### T07 — First-seal waterfall

File: `T07_first_seal_stage.csv`

Columns:

```text
projection_metric, codec, method, selector, first_seal_stage,
rows, fraction_of_rows, cumulative_fraction
```

Stages should include:

```text
base_only
rank4_q4
rank4_q8
rank8_q8
rank16_q8
rank32_q8
exact_residual_row
```

### T08 — Complete-vector and complete-layer sealing

File: `T08_complete_seal_rates.csv`

Columns:

```text
layer, cumulative_rank, coefficient_precision, gate_vector_seal,
up_vector_seal, gate_and_up_seal, down_expert_vector_seal,
down_aggregate_vector_seal, complete_layer_linear_repair_seal,
occurrences
```

### T09 — Per-layer difficulty

File: `T09_layer_difficulty.csv`

Columns:

```text
layer, projection_metric, rank4_u, rank8_u, rank16_u,
rank32_u, first_seal_rank_p50, first_seal_rank_p90,
metadata_bytes_per_occurrence, fallback_bytes_per_occurrence,
total_bytes_per_occurrence, complete_vector_seal_fraction,
mean_radius_ulps, p90_radius_ulps
```

Create a heatmap from this table.

### T10 — Per-expert difficulty and routing frequency

File: `T10_expert_difficulty.csv`

Columns:

```text
layer, expert, occurrences, routing_share, gate_u_rank16,
up_u_rank16, down_u_rank16, first_seal_rank_p50,
fallback_bytes_per_occurrence, hard_case_fraction
```

Include correlation between routing frequency and repair difficulty.

### T11 — Error-budget decomposition

File: `T11_error_budget.csv`

Columns:

```text
projection_metric, layer, cumulative_rank, coefficient_precision,
rows, coeff_error_radius_mean, tail_error_radius_mean,
arithmetic_error_radius_mean, total_radius_mean,
coeff_share, tail_share, arithmetic_share,
rounding_clearance_p10, rounding_clearance_p50,
rounding_clearance_p90, radius_ulps_p50, radius_ulps_p90
```

This determines whether to increase coefficient precision, rank, or use exact rows.

### T12 — Codebook branch occupancy and support

File: `T12_branch_occupancy.csv`

Columns:

```text
split, layer, projection, tree_path, cumulative_rank,
occurrences, occupancy_fraction, unique_sequences,
validation_cost_mean, test_cost_mean, samples_per_leaf,
pruned
```

### T13 — Selector quality and regret

File: `T13_selector_regret.csv`

Columns:

```text
selector, layer, projection, decisions, exact_path_match_fraction,
top2_path_coverage, oracle_bytes, selected_bytes,
byte_regret_fraction, p50_regret_bytes, p90_regret_bytes,
extra_fallback_rows
```

## Tier 2 — System and break-even diagnostics

### T14 — Exact residual-row fallback distribution

File: `T14_fallback_distribution.csv`

Columns:

```text
projection_metric, cumulative_rank, coefficient_precision,
occurrences, fallback_rows_mean, fallback_rows_p50,
fallback_rows_p90, fallback_rows_p99,
fallback_bytes_mean, fallback_bytes_p90,
zero_fallback_occurrence_fraction
```

### T15 — Traffic and PCIe model

File: `T15_traffic_pcie.csv`

Columns:

```text
method, selector, codec, cumulative_rank, coefficient_precision,
basis_bytes, coefficient_bytes, radius_bytes, preview_bytes,
exact_row_bytes, total_bytes, fraction_of_full_residual,
overfetch_factor, serialized_ms_20gbps, serialized_ms_50gbps,
serialized_ms_60gbps, assumed_overlap_ms, blocking_ms_20gbps,
blocking_ms_50gbps, blocking_ms_60gbps
```

### T16 — Compute and measured timing

File: `T16_compute_timing.csv`

Columns:

```text
stage, projection, cumulative_rank, coefficient_precision,
macs, scalar_ops, bytes_read_vram, bytes_read_host,
kernel_or_call_count, cpu_ms_measured, gpu_ms_measured,
h2d_ms_measured, sync_ms_measured, samples, timing_status
```

Never mix measured and modeled time without a status column.

### T17 — Break-even action decisions

File: `T17_action_break_even.csv`

Columns:

```text
current_stage, projection, candidate_action, decisions_selected,
selection_fraction, predicted_cost_bytes_equivalent,
actual_cost_bytes_equivalent, bytes_saved_vs_exact_rows,
bytes_saved_vs_next_rank, oracle_action_match_fraction
```

Candidate actions:

```text
increase_coefficient_precision
add_rank_band
stream_exact_rows
```

### T18 — Memory footprint

File: `T18_memory_footprint.csv`

Columns:

```text
location, component, bytes, mib, gib, resident_or_streamed,
scales_with_layers, scales_with_experts, scales_with_context,
notes
```

Include:

- Q8FP2 base;
- exact resident backbone if present;
- basis trees;
- root coefficients;
- branch previews;
- metadata ring buffers;
- host Q8 weights;
- host codebooks;
- activation traces;
- temporary arrays.

### T19 — Throughput projection

File: `T19_throughput_projection.csv`

Columns:

```text
scenario, compute_ms, rank_eval_ms, selector_ms, h2d_total_ms,
h2d_blocking_ms, exact_row_compute_ms, other_ms, total_ms,
projected_tokens_per_second, pcie_gbps, overlap_policy,
relative_to_cpu_repair, relative_to_hypothetical_all_resident_q8,
measured_or_modeled
```

Include at least:

- CPU repair relay baseline;
- global fixed rank basis;
- tree with oracle selector;
- tree with preview selector;
- exact residual streaming only;
- hypothetical fully resident Q8.

### T20 — Soundness and failure audit

File: `T20_soundness_audit.csv`

Columns:

```text
check, projection, codec, method, rank, precision,
cases, failures, worst_violation, status, notes
```

Mandatory checks:

```text
q8_reconstruction
interval_contains_reference
sealed_value_equals_reference
fallback_equals_reference
aggregate_interval_contains_reference
orthogonality
nonfinite_values
rounding_midpoint_cases
```

## Tier 3 — High-value debugging tables

### T21 — Hard cases

File: `T21_hard_cases.csv`

Keep the top difficult cases by fallback bytes and negative sealing clearance.

Columns:

```text
sample_id, sequence_id, token_position, layer, expert, projection,
codec, tree_path, rank, precision, activation_norm, x_perp_norm,
rho, centre, radius, radius_ulps, rounding_clearance,
coeff_error, tail_error, arithmetic_error,
selected_fallback_rows, fallback_bytes, reference_value_summary
```

### T22 — Generalization slices

File: `T22_generalization.csv`

Columns:

```text
split, prompt_domain, context_bucket, routing_frequency_bucket,
projection_metric, rank, precision, unresolved_fraction,
complete_vector_seal_fraction, total_bytes_per_occurrence,
sequences, occurrences
```

## Required Markdown summary

`REPORT.md` must include compact Markdown versions of at least:

- T02, T03, T04;
- T06, T07, T08;
- T11, T13;
- T15, T16, T18, T19, T20.

The report must distinguish:

- mathematical-reference results;
- captured-backend results;
- measured timings;
- modeled timings;
- pilot versus held-out test data.

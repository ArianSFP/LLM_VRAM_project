export const SCHEMA_VERSION = "token-certification-reporting-v1";

export const EVIDENCE_GRADES = Object.freeze([
  "empirical_shadow_agreement",
  "nominal_vjp_oracle",
  "rigorous_suffix_certificate",
  "empirical_capture_backend_certificate",
  "production_backend_validated",
]);

export const EVIDENCE_GRADE_DETAILS = Object.freeze({
  empirical_shadow_agreement: Object.freeze({
    code: "A",
    may_issue_certificate: false,
    description: "Empirical shadow/target comparison; not a mathematical certificate.",
  }),
  nominal_vjp_oracle: Object.freeze({
    code: "B",
    may_issue_certificate: false,
    description: "Nominal local VJP diagnostic; not valid over a nonlinear uncertainty region.",
  }),
  rigorous_suffix_certificate: Object.freeze({
    code: "C",
    may_issue_certificate: true,
    description: "Sound analytical bounds for every uncertain operation in the certified suffix.",
  }),
  empirical_capture_backend_certificate: Object.freeze({
    code: "D",
    may_issue_certificate: true,
    description: "Rigorous suffix certificate plus a separately labelled empirical backend envelope.",
  }),
  production_backend_validated: Object.freeze({
    code: "E",
    may_issue_certificate: true,
    description: "Reserved for post-upgrade recertification against measured production kernels.",
  }),
});

export const ROW_IDENTITY_COLUMNS = Object.freeze([
  "run_id",
  "model_sha256",
  "trace_sha256",
  "split",
  "evidence_grade",
  "candidate_source",
  "suffix_depth",
  "approximation_scope",
  "codec",
  "basis",
  "rank",
  "coefficient_precision",
  "competitor_k",
  "target_dtype",
]);

const METRIC_COLUMNS = Object.freeze({
  trace_coverage: [
    "sequence_id", "prompt_domain", "token_position", "context_length",
    "trace_schema", "arrays_present", "arrays_missing", "raw_dtypes",
    "backend_metadata_present", "checksum_valid", "model_hash_valid",
    "shape_stride_valid", "routing_semantics_valid", "coverage_status", "notes",
  ],
  backend_equivalence: [
    "sequence_id", "token_position", "backend_name", "backend_version",
    "callback_enabled_token_id", "callback_disabled_token_id",
    "token_equal", "max_abs_logit_diff", "final_hidden_max_abs_diff",
    "final_normalised_max_abs_diff", "router_sets_equal", "routing_weights_max_abs_diff",
    "selected_outputs_max_abs_diff", "tie_convention", "equivalence_status", "notes",
  ],
  candidate_agreement: [
    "tokens_evaluated", "candidate_correct_count", "top_token_agreement",
    "top2_containment", "topk_containment", "exact_margin_mean",
    "shadow_margin_mean", "exact_margin_error_mean", "router_agreement",
    "mtp_context_valid", "notes",
  ],
  exact_margin_distribution: [
    "tokens_evaluated", "margin_mean", "margin_p10", "margin_p25", "margin_p50",
    "margin_p75", "margin_p90", "margin_p99", "margin_min", "margin_max",
  ],
  shadow_margin_distribution: [
    "tokens_evaluated", "margin_mean", "margin_p10", "margin_p25", "margin_p50",
    "margin_p75", "margin_p90", "margin_p99", "margin_min", "margin_max",
    "margin_error_mean", "margin_error_p90", "margin_error_p99",
  ],
  token_certification_by_rank: [
    "tokens_evaluated", "candidate_correct_count", "certified_token_count",
    "unconditional_certification_rate", "conditional_certification_rate",
    "ambiguous_token_count", "ambiguous_token_rate", "false_certificate_count",
    "false_certificate_rate", "cumulative_certification_rate",
    "newly_certified_at_rank", "zero_rank_certification_rate",
    "rank_8_certification_rate", "rank_16_certification_rate",
    "rank_32_certification_rate", "rank_64_certification_rate", "notes",
  ],
  conditional_certification: [
    "tokens_evaluated", "candidate_correct_count", "certified_correct_candidate_count",
    "conditional_certification_rate", "ci_lower_95", "ci_upper_95",
    "bootstrap_replicates", "bootstrap_seed",
  ],
  unconditional_certification: [
    "tokens_evaluated", "certified_token_count", "unconditional_certification_rate",
    "false_certificate_count", "false_certificate_rate", "ci_lower_95",
    "ci_upper_95", "bootstrap_replicates", "bootstrap_seed",
  ],
  first_certification_rank: [
    "tokens_evaluated", "ever_certified_count", "rank_value", "token_count",
    "token_fraction", "rank_p50", "rank_p90", "rank_p95", "rank_p99",
    "uncertified_count", "ci_lower_95", "ci_upper_95",
  ],
  certificate_slack: [
    "tokens_evaluated", "certified_token_count", "slack_min", "slack_p10",
    "slack_p25", "slack_p50", "slack_p75", "slack_p90", "slack_p99",
    "slack_max", "strict_positive_check",
  ],
  bound_tightness: [
    "sequence_id", "token_position", "candidate_token_id", "competitor_token_id",
    "shadow_margin", "exact_margin", "actual_margin_error", "rigorous_bound",
    "bound_over_actual_error", "actual_error_over_bound", "containment_holds",
    "certificate_slack", "worst_competitor", "tight_competitors_required",
  ],
  nominal_oracle_vs_rigorous: [
    "sequence_id", "token_position", "site", "layer", "projection",
    "competitor_token_id", "shadow_margin", "actual_local_margin_error",
    "actual_suffix_margin_error", "nominal_oracle_bound", "rigorous_bound",
    "rigorous_over_nominal", "nominal_positive", "rigorous_positive", "notes",
  ],
  error_budget: [
    "sequence_id", "token_position", "competitor_token_id", "total_bound",
    "rank_tail_contribution", "coefficient_contribution",
    "basis_quantisation_contribution", "arithmetic_contribution",
    "nonlinear_contribution", "router_contribution", "backend_contribution",
    "vocabulary_tail_contribution", "dominant_contribution", "containment_holds",
  ],
  vocabulary_competitors: [
    "sequence_id", "token_position", "candidate_token_id", "competitor_token_id",
    "shadow_rank", "shadow_margin", "pairwise_bound", "lower_bounded_margin",
    "treated_tightly", "eliminated", "worst_competitor",
  ],
  vocabulary_tail: [
    "sequence_id", "token_position", "candidate_token_id", "tight_set_size",
    "tail_size", "candidate_lower_logit", "maximum_tail_upper_logit",
    "coarse_tail_bound", "tail_eliminated", "tail_blocked_certificate",
    "automatic_expansions", "final_tight_set_size",
  ],
  router_certification: [
    "sequence_id", "token_position", "layer", "shadow_expert_ids",
    "exact_expert_ids", "topk_agreement", "selected_lower_min",
    "unselected_upper_max", "router_boundary_margin", "route_certified",
    "first_certification_rank", "ambiguous_route", "repair_action",
  ],
  suffix_depth_results: [
    "tokens_evaluated", "candidate_correct_count", "certified_token_count",
    "unconditional_certification_rate", "conditional_certification_rate",
    "false_certificate_count", "unsupported_first_operation",
    "mean_bytes_before_certificate", "mean_time_to_certificate_ms", "notes",
  ],
  approximation_scope_results: [
    "tokens_evaluated", "candidate_correct_count", "certified_token_count",
    "unconditional_certification_rate", "conditional_certification_rate",
    "false_certificate_count", "mean_rigorous_bound", "mean_certificate_slack",
    "mean_bytes_before_certificate", "notes",
  ],
  basis_comparison: [
    "tokens_evaluated", "training_sequence_count", "validation_sequence_count",
    "test_sequence_count", "basis_payload_bytes", "certified_token_count",
    "unconditional_certification_rate", "conditional_certification_rate",
    "false_certificate_count", "mean_first_certification_rank",
    "mean_total_bytes", "selection_frozen_before_test", "notes",
  ],
  coefficient_precision: [
    "tokens_evaluated", "coefficient_payload_bytes", "coefficient_scale_bytes",
    "basis_payload_bytes", "basis_scale_bytes", "radius_metadata_bytes",
    "competitor_metadata_bytes", "selector_metadata_bytes", "alignment_bytes",
    "padding_bytes", "row_mask_bytes", "fallback_request_bytes",
    "coefficient_error_bound", "certified_token_count",
    "unconditional_certification_rate", "false_certificate_count", "notes",
  ],
  rank_gain_per_byte: [
    "rank_from", "rank_to", "incremental_rank_bytes", "incremental_metadata_bytes",
    "incremental_certified_tokens", "incremental_certification_rate",
    "certificates_per_kib", "cumulative_bytes", "cumulative_certification_rate",
  ],
  exact_repair_actions: [
    "sequence_id", "token_position", "action", "action_order",
    "pre_action_slack", "post_action_slack", "certified_after_action",
    "logical_repair_bytes", "cpu_macs", "cpu_elapsed_ms", "nvme_logical_bytes",
    "nvme_observed_bytes", "certificate_recomputed", "selected_by_policy",
    "oracle_best_action", "notes",
  ],
  oracle_action_regret: [
    "sequence_id", "token_position", "selected_action", "oracle_action",
    "selected_cost", "oracle_cost", "absolute_regret", "relative_regret",
    "selected_certified", "oracle_certified", "cost_unit",
  ],
  cpu_repair_relay: [
    "sequence_id", "token_position", "speculative_block_size",
    "cpu_exact_verification_ms", "shadow_draft_ms", "time_to_first_certificate_ms",
    "tokens_certified_before_cpu", "accepted_exact_prefix", "rejected_suffix_length",
    "exact_state_catch_up_ms", "authoritative_state_available_ms",
    "logical_nvme_bytes", "observed_nvme_bytes", "cpu_macs",
    "pcie_result_bytes", "certificate_before_cpu", "early_token_latency_saved_ms",
    "cpu_work_avoided", "cpu_work_hidden", "end_to_end_authoritative_tokens_per_second",
  ],
  speculative_depth: [
    "tokens_evaluated", "speculative_token_depth", "candidate_correct_count",
    "certified_token_count", "unconditional_certification_rate",
    "conditional_certification_rate", "false_certificate_count",
    "state_uncertainty_rigorously_propagated", "accepted_exact_prefix",
    "rejected_suffix_length", "notes",
  ],
  domain_generalisation: [
    "prompt_domain", "sequence_count", "tokens_evaluated",
    "candidate_correct_count", "top_token_agreement", "certified_token_count",
    "unconditional_certification_rate", "conditional_certification_rate",
    "false_certificate_count", "mean_first_certification_rank",
    "mean_bytes_before_certificate",
  ],
  margin_deciles: [
    "decile_kind", "decile", "lower_edge", "upper_edge", "tokens_evaluated",
    "candidate_correct_count", "certified_token_count",
    "unconditional_certification_rate", "conditional_certification_rate",
    "false_certificate_count", "mean_first_certification_rank",
  ],
  hard_tokens: [
    "sequence_id", "prompt_domain", "token_position", "context_length",
    "exact_target_token_id", "candidate_token_id", "candidate_correct",
    "exact_top1_top2_margin", "shadow_margin", "certificate_slack",
    "first_certification_rank", "blocking_reason", "worst_competitor_token_id",
    "dominant_layer", "exact_repair_that_certifies", "total_repair_bytes",
  ],
  hard_layers: [
    "layer", "tokens_affected", "ambiguities_attributed", "ambiguity_fraction",
    "rank_tail_bound_mean", "nonlinear_bound_mean", "router_ambiguity_count",
    "hardest_layer_rank", "top1_layer_concentration", "top5_layer_concentration",
    "top10_layer_concentration",
  ],
  hard_routes: [
    "sequence_id", "token_position", "layer", "topk_boundary_margin",
    "shadow_expert_ids", "exact_expert_ids", "topk_agreement",
    "route_certified", "first_certification_rank", "ambiguity_contribution",
    "repair_action",
  ],
  resource_usage: [
    "sequence_id", "token_position", "stage", "wall_time_ms", "cpu_time_ms",
    "working_set_bytes", "private_bytes", "peak_working_set_bytes",
    "page_fault_count", "read_bytes", "write_bytes",
    "timing_label", "measurement_method",
  ],
  nvme_io: [
    "sequence_id", "token_position", "stage", "logical_read_bytes",
    "logical_write_bytes", "observed_read_bytes", "observed_write_bytes",
    "read_operations", "write_operations", "queue_depth", "elapsed_ms",
    "measurement_method",
  ],
  memory_footprint: [
    "stage", "mapped_model_bytes", "resident_model_bytes", "working_set_bytes",
    "private_bytes", "gpu_allocated_bytes", "gpu_reserved_bytes",
    "rank_metadata_resident_bytes", "trace_buffer_bytes",
    "peak_total_host_bytes", "measurement_method",
  ],
  soundness_audit: [
    "check_name", "audit_scope", "checks_executed", "failures",
    "status", "first_failure_id", "false_certificate_count",
    "margin_containment_failures", "router_certificate_failures",
    "vocabulary_tail_failures", "coefficient_error_omissions",
    "nonlinear_nominal_substitutions", "split_leakage_count",
    "callback_mismatch_count", "hash_mismatch_count", "resume_mismatch_count",
    "state_certificate_conflation_count", "notes",
  ],
  failure_reproductions: [
    "failure_id", "failure_type", "sequence_id", "token_position",
    "layer", "expert", "projection", "candidate_token_id",
    "exact_target_token_id", "competitor_token_id", "shadow_margin",
    "exact_margin", "bound", "certificate_slack", "router_set",
    "exact_route", "basis_sha256", "config_sha256", "reproduction_command",
    "failure_artifact_sha256",
  ],
  confidence_intervals: [
    "metric", "point_estimate", "ci_lower_95", "ci_upper_95",
    "bootstrap_replicates", "bootstrap_seed", "cluster_unit",
    "sequence_count", "token_count", "interval_grade", "notes",
  ],
});

export const REQUIRED_TABLE_NAMES = Object.freeze(Object.keys(METRIC_COLUMNS));

export const TABLE_SCHEMAS = Object.freeze(
  Object.fromEntries(
    Object.entries(METRIC_COLUMNS).map(([name, columns]) => [
      name,
      Object.freeze([...ROW_IDENTITY_COLUMNS, ...columns]),
    ]),
  ),
);

const CERTIFICATE_TABLES = new Set([
  "token_certification_by_rank",
  "conditional_certification",
  "unconditional_certification",
  "first_certification_rank",
  "certificate_slack",
  "bound_tightness",
  "error_budget",
  "vocabulary_competitors",
  "vocabulary_tail",
  "router_certification",
  "suffix_depth_results",
  "approximation_scope_results",
  "basis_comparison",
  "coefficient_precision",
  "rank_gain_per_byte",
  "exact_repair_actions",
  "oracle_action_regret",
  "cpu_repair_relay",
  "speculative_depth",
]);

const NOMINAL_ONLY_TABLES = new Set(["nominal_oracle_vs_rigorous"]);

function requireNonEmpty(row, column) {
  const value = row[column];
  if (value === undefined || value === null || String(value).trim() === "") {
    throw new Error(`Missing required row identity field: ${column}`);
  }
}

export function validateEvidenceGrade(grade) {
  if (!EVIDENCE_GRADES.includes(grade)) {
    throw new Error(
      `Invalid evidence_grade ${JSON.stringify(grade)}; expected exactly one of ${EVIDENCE_GRADES.join(", ")}`,
    );
  }
  return grade;
}

export function evidenceMayIssueCertificate(grade) {
  validateEvidenceGrade(grade);
  return EVIDENCE_GRADE_DETAILS[grade].may_issue_certificate;
}

export function validateRowIdentity(row) {
  if (!row || typeof row !== "object" || Array.isArray(row)) {
    throw new Error("A result row must be an object");
  }
  for (const column of ROW_IDENTITY_COLUMNS) requireNonEmpty(row, column);
  validateEvidenceGrade(row.evidence_grade);

  for (const shaField of ["model_sha256", "trace_sha256"]) {
    if (!/^[0-9a-f]{64}$/.test(String(row[shaField]))) {
      throw new Error(`${shaField} must be a lowercase 64-character SHA-256`);
    }
  }
  for (const integerField of ["suffix_depth", "rank", "competitor_k"]) {
    const numeric = Number(row[integerField]);
    if (!Number.isSafeInteger(numeric) || numeric < 0) {
      throw new Error(`${integerField} must be a non-negative safe integer`);
    }
  }
  return row;
}

export function validateTableRow(tableName, row, { rejectUnknownColumns = true } = {}) {
  const columns = TABLE_SCHEMAS[tableName];
  if (!columns) throw new Error(`Unknown required table: ${tableName}`);
  validateRowIdentity(row);

  if (CERTIFICATE_TABLES.has(tableName) && !evidenceMayIssueCertificate(row.evidence_grade)) {
    throw new Error(
      `${tableName} cannot contain evidence grade ${row.evidence_grade}; grades A and B cannot issue certificates`,
    );
  }
  if (NOMINAL_ONLY_TABLES.has(tableName) && row.evidence_grade !== "nominal_vjp_oracle") {
    throw new Error(`${tableName} requires evidence grade nominal_vjp_oracle`);
  }

  if (rejectUnknownColumns) {
    const allowed = new Set(columns);
    const unknown = Object.keys(row).filter((key) => !allowed.has(key));
    if (unknown.length > 0) {
      throw new Error(`Unknown columns for ${tableName}: ${unknown.join(", ")}`);
    }
  }
  return row;
}

export function assertStrictCertificateDecision({
  certificate_slack,
  certified,
  candidate_token_id,
  exact_target_token_id,
}) {
  const slack = Number(certificate_slack);
  if (!Number.isFinite(slack)) throw new Error("certificate_slack must be finite");
  const expected = slack > 0;
  if (Boolean(certified) !== expected) {
    throw new Error(`Certificate decision must use strict slack > 0; slack=${slack}`);
  }
  if (expected && String(candidate_token_id) !== String(exact_target_token_id)) {
    throw new Error("False certificate: certified candidate differs from exact target");
  }
  return true;
}


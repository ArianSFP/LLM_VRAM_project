import {
  REQUIRED_TABLE_NAMES,
  SCHEMA_VERSION,
} from "./reporting_schema.mjs";
import {
  atomicWriteJson,
  atomicWriteText,
  readJson,
  resolveInside,
} from "./reporting_io.mjs";
import { readTable } from "./run_scaffold.mjs";

function unavailable(reason) {
  return { status: "unavailable", reason };
}

function exactRows(rows, columns) {
  if (rows.length === 0) return unavailable("source table has no measurement rows");
  return {
    status: "available_as_reported_rows",
    aggregation: "none",
    rows: rows.map((row) => Object.fromEntries(columns.map((column) => [column, row[column]]))),
  };
}

function runScopeFalseCertificateCount(soundnessRows) {
  const candidates = soundnessRows.filter(
    (row) => row.audit_scope === "run"
      && row.check_name === "false_token_certificate"
      && row.status === "pass",
  );
  if (candidates.length !== 1) {
    return unavailable("requires exactly one passing run-scope false_token_certificate audit row");
  }
  const value = candidates[0].false_certificate_count;
  if (!/^\d+$/.test(value)) return unavailable("run-scope false_certificate_count is not an integer");
  return {
    status: "available",
    value: Number(value),
    source: "soundness_audit.csv",
    source_rule: "single passing run-scope false_token_certificate row",
  };
}

export async function aggregateRun(runDir) {
  const config = await readJson(resolveInside(runDir, "resolved_config.json"));
  const inventory = {};
  const data = {};
  for (const tableName of REQUIRED_TABLE_NAMES) {
    const rows = await readTable(runDir, tableName);
    data[tableName] = rows;
    inventory[tableName] = {
      row_count: rows.length,
      status: rows.length > 0 ? "available" : "unavailable",
    };
  }
  const totalRows = Object.values(inventory).reduce((sum, item) => sum + item.row_count, 0);
  return {
    schema_version: SCHEMA_VERSION,
    run_id: config.run_id,
    status: totalRows > 0 ? "measurements_present" : "initialized",
    data_availability: totalRows > 0 ? "partial_or_complete_measurements" : "no_measurement_rows",
    warning: "No absent measurement is converted to zero. Reported-row arrays are not pooled across configurations.",
    primary_metrics: {
      candidate_agreement_by_rank: exactRows(
        data.candidate_agreement,
        ["split", "evidence_grade", "candidate_source", "rank", "tokens_evaluated", "candidate_correct_count", "top_token_agreement"],
      ),
      rigorous_certification_by_rank: exactRows(
        data.token_certification_by_rank.filter(
          (row) => row.evidence_grade === "rigorous_suffix_certificate",
        ),
        [
          "split", "evidence_grade", "candidate_source", "suffix_depth",
          "approximation_scope", "basis", "rank", "coefficient_precision",
          "competitor_k", "tokens_evaluated", "certified_token_count",
          "unconditional_certification_rate", "conditional_certification_rate",
          "false_certificate_count",
        ],
      ),
      empirical_backend_certification_by_rank: exactRows(
        data.token_certification_by_rank.filter(
          (row) => row.evidence_grade === "empirical_capture_backend_certificate",
        ),
        [
          "split", "evidence_grade", "candidate_source", "suffix_depth",
          "approximation_scope", "basis", "rank", "coefficient_precision",
          "competitor_k", "tokens_evaluated", "certified_token_count",
          "unconditional_certification_rate", "conditional_certification_rate",
          "false_certificate_count",
        ],
      ),
      false_certificate_count: runScopeFalseCertificateCount(data.soundness_audit),
      first_certification_rank: exactRows(
        data.first_certification_rank,
        ["split", "evidence_grade", "candidate_source", "rank_p50", "rank_p90", "rank_p95", "rank_p99", "uncertified_count"],
      ),
      certificate_slack: exactRows(
        data.certificate_slack,
        ["split", "evidence_grade", "candidate_source", "slack_min", "slack_p10", "slack_p50", "slack_p90", "slack_p99"],
      ),
      cpu_repair_relay: exactRows(
        data.cpu_repair_relay,
        [
          "split", "evidence_grade", "candidate_source", "sequence_id",
          "token_position", "speculative_block_size", "time_to_first_certificate_ms",
          "cpu_exact_verification_ms", "certificate_before_cpu",
          "exact_state_catch_up_ms", "cpu_work_avoided", "cpu_work_hidden",
        ],
      ),
    },
    table_inventory: inventory,
  };
}

function metricMarkdown(label, metric) {
  if (metric.status === "unavailable") return `- ${label}: unavailable — ${metric.reason}`;
  if (metric.status === "available") return `- ${label}: ${metric.value} (${metric.source})`;
  return `- ${label}: ${metric.rows.length} explicitly reported configuration row(s); no cross-configuration pooling`;
}

export async function generateRunReport(runDir) {
  const summary = await aggregateRun(runDir);
  await atomicWriteJson(resolveInside(runDir, "summary.json"), summary);

  const lines = [
    "# Run report",
    "",
    `Run: \`${summary.run_id}\``,
    "",
    "## Evidence availability",
    "",
    summary.data_availability === "no_measurement_rows"
      ? "No experimental measurement rows are available. This report makes no efficacy, soundness, or performance claim."
      : "One or more measurement tables contain rows. Each row retains its full configuration and evidence-grade identity.",
    "",
    "Empty tables and blank fields are treated as unavailable evidence, never as measured zeros.",
    "",
    "## Primary metrics",
    "",
    metricMarkdown("Candidate agreement by rank", summary.primary_metrics.candidate_agreement_by_rank),
    metricMarkdown("Rigorous certification by rank", summary.primary_metrics.rigorous_certification_by_rank),
    metricMarkdown(
      "Empirical-backend certificate results by rank",
      summary.primary_metrics.empirical_backend_certification_by_rank,
    ),
    metricMarkdown("Run-scope false certificate count", summary.primary_metrics.false_certificate_count),
    metricMarkdown(
      "First-certification rank (evidence grade shown)",
      summary.primary_metrics.first_certification_rank,
    ),
    metricMarkdown(
      "Certificate slack (evidence grade shown)",
      summary.primary_metrics.certificate_slack,
    ),
    metricMarkdown("CPU repair relay", summary.primary_metrics.cpu_repair_relay),
    "",
    "## Required table inventory",
    "",
    "| Table | Rows | Availability |",
    "|---|---:|---|",
    ...Object.entries(summary.table_inventory).map(
      ([name, item]) => `| ${name}.csv | ${item.row_count} | ${item.status} |`,
    ),
    "",
    "## Interpretation guardrails",
    "",
    "- Evidence grades A and B are not mathematical certificates.",
    "- A certificate requires strict positive slack and full-vocabulary coverage.",
    "- Token certification does not certify hidden, recurrent, or KV state.",
    "- Timing belongs to the low-memory NVMe experiment and is not production throughput.",
    "",
  ];
  await atomicWriteText(resolveInside(runDir, "REPORT.md"), `${lines.join("\n")}\n`);
  await atomicWriteText(
    resolveInside(runDir, "STATUS.md"),
    `# Run status\n\nStatus: \`${summary.status}\`\n\nData availability: \`${summary.data_availability}\`\n\nSee \`summary.json\` and \`REPORT.md\`. No absent result is represented as zero.\n`,
  );
  return summary;
}

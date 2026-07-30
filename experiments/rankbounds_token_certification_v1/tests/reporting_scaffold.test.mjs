import assert from "node:assert/strict";
import { mkdir, readFile, rm } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  EVIDENCE_GRADES,
  REQUIRED_TABLE_NAMES,
  ROW_IDENTITY_COLUMNS,
  TABLE_SCHEMAS,
  assertStrictCertificateDecision,
  validateTableRow,
} from "../src/reporting_schema.mjs";
import {
  canonicalJson,
  parseCsv,
  resolveInside,
  sha256Canonical,
} from "../src/reporting_io.mjs";
import {
  assertResumeStateMatches,
  initialiseRun,
  resumeRun,
  runDirectory,
  writeCheckpoint,
  writeTable,
} from "../src/run_scaffold.mjs";
import { generateRunReport } from "../src/report_generator.mjs";

const workDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const testRoot = resolveInside(workDir, "tmp", "reporting_scaffold_tests");
const shaA = "a".repeat(64);
const shaB = "b".repeat(64);

function identity(overrides = {}) {
  return {
    run_id: "unit-run",
    model_sha256: shaA,
    trace_sha256: shaB,
    split: "test",
    evidence_grade: "rigorous_suffix_certificate",
    candidate_source: "base_only_shadow",
    suffix_depth: 1,
    approximation_scope: "final_down_only",
    codec: "q8fp2",
    basis: "activation_pca",
    rank: 8,
    coefficient_precision: "float16",
    competitor_k: 16,
    target_dtype: "q8_0",
    ...overrides,
  };
}

test.before(async () => {
  assert.equal(resolveInside(workDir, "tmp").startsWith(workDir), true);
  await rm(testRoot, { recursive: true, force: true });
  await mkdir(testRoot, { recursive: true });
});

test("evidence grades are exact and certificate grades are enforced", () => {
  assert.deepEqual(EVIDENCE_GRADES, [
    "empirical_shadow_agreement",
    "nominal_vjp_oracle",
    "rigorous_suffix_certificate",
    "empirical_capture_backend_certificate",
    "production_backend_validated",
  ]);
  assert.throws(
    () => validateTableRow("token_certification_by_rank", identity({
      evidence_grade: "nominal_vjp_oracle",
    })),
    /cannot issue certificates/,
  );
  assert.doesNotThrow(
    () => validateTableRow("token_certification_by_rank", identity()),
  );
});

test("all required table headers begin with the canonical row identity", () => {
  assert.equal(REQUIRED_TABLE_NAMES.length, 36);
  for (const tableName of REQUIRED_TABLE_NAMES) {
    assert.deepEqual(TABLE_SCHEMAS[tableName].slice(0, ROW_IDENTITY_COLUMNS.length), ROW_IDENTITY_COLUMNS);
    assert.equal(new Set(TABLE_SCHEMAS[tableName]).size, TABLE_SCHEMAS[tableName].length);
  }
});

test("CSV parser preserves quoted commas, quotes, and line breaks", () => {
  const parsed = parseCsv('a,b\n"x,y","q""z"\n"line\nbreak",ok\n');
  assert.deepEqual(parsed, {
    columns: ["a", "b"],
    rows: [
      { a: "x,y", b: 'q"z' },
      { a: "line\nbreak", b: "ok" },
    ],
  });
});

test("strict certificate contract rejects ties and false certificates", () => {
  assert.doesNotThrow(() => assertStrictCertificateDecision({
    certificate_slack: 0.01,
    certified: true,
    candidate_token_id: 7,
    exact_target_token_id: 7,
  }));
  assert.throws(() => assertStrictCertificateDecision({
    certificate_slack: 0,
    certified: true,
    candidate_token_id: 7,
    exact_target_token_id: 7,
  }), /strict slack/);
  assert.throws(() => assertStrictCertificateDecision({
    certificate_slack: 0.01,
    certified: true,
    candidate_token_id: 7,
    exact_target_token_id: 8,
  }), /False certificate/);
});

test("run initialization is isolated, complete, and refuses overwrite", async () => {
  const isolatedWork = resolveInside(testRoot, "initialization");
  await mkdir(resolveInside(isolatedWork, "runs"), { recursive: true });
  const result = await initialiseRun({
    workDir: isolatedWork,
    runId: "unit-run",
    resolvedConfig: { bootstrap_seed: 19071991, ranks: [0, 2, 4, 8] },
    provenance: { evidence: "controlled_test" },
  });
  assert.equal(result.required_table_count, 36);
  for (const tableName of REQUIRED_TABLE_NAMES) {
    const text = await readFile(resolveInside(result.run_dir, "tables", `${tableName}.csv`), "utf8");
    assert.deepEqual(parseCsv(text).columns, TABLE_SCHEMAS[tableName]);
    assert.equal(parseCsv(text).rows.length, 0);
  }
  await assert.rejects(
    initialiseRun({
      workDir: isolatedWork,
      runId: "unit-run",
      resolvedConfig: {},
      provenance: {},
    }),
    /already exists/,
  );
});

test("checkpoint chain and resume are deterministic", async () => {
  const isolatedWork = resolveInside(testRoot, "checkpoint");
  await mkdir(resolveInside(isolatedWork, "runs"), { recursive: true });
  const initialized = await initialiseRun({
    workDir: isolatedWork,
    runId: "checkpoint-run",
    resolvedConfig: { seed: 42, ranks: [0, 2] },
    provenance: { scope: "controlled_test" },
  });
  const inputSha256 = "c".repeat(64);
  const first = await writeCheckpoint({
    runDir: initialized.run_dir,
    sequence: 0,
    stage: "trace_validation",
    state: { committed_positions: [1, 2], next_index: 2 },
    inputSha256,
  });
  const repeated = await writeCheckpoint({
    runDir: initialized.run_dir,
    sequence: 0,
    stage: "trace_validation",
    state: { next_index: 2, committed_positions: [1, 2] },
    inputSha256,
  });
  assert.equal(first.checkpoint_sha256, repeated.checkpoint_sha256);
  await assert.rejects(
    writeCheckpoint({
      runDir: initialized.run_dir,
      sequence: 0,
      stage: "trace_validation",
      state: { next_index: 3 },
      inputSha256,
    }),
    /non-deterministic/,
  );
  const second = await writeCheckpoint({
    runDir: initialized.run_dir,
    sequence: 1,
    stage: "empirical_headroom",
    state: { next_index: 4, completed_ranks: [0, 2] },
    inputSha256,
  });
  assert.equal(second.previous_checkpoint_sha256, first.checkpoint_sha256);
  const resumed = await resumeRun({
    workDir: isolatedWork,
    runId: "checkpoint-run",
    expectedConfigSha256: initialized.resolved_config_sha256,
    expectedInputSha256: inputSha256,
  });
  assert.equal(resumed.checkpoint_count, 2);
  assert.equal(resumed.latest_checkpoint.checkpoint_sha256, second.checkpoint_sha256);
  assert.equal(
    assertResumeStateMatches(
      { next_index: 4, completed_ranks: [0, 2] },
      resumed.latest_checkpoint.state,
    ),
    sha256Canonical(resumed.latest_checkpoint.state),
  );
  assert.throws(
    () => assertResumeStateMatches({ next_index: 5 }, resumed.latest_checkpoint.state),
    /Resume determinism failure/,
  );
});

test("report generation preserves unavailable as unavailable, never zero", async () => {
  const runDir = runDirectory(resolveInside(testRoot, "initialization"), "unit-run");
  const empty = await generateRunReport(runDir);
  assert.equal(empty.data_availability, "no_measurement_rows");
  assert.equal(empty.primary_metrics.false_certificate_count.status, "unavailable");
  assert.equal("value" in empty.primary_metrics.false_certificate_count, false);
  const report = await readFile(resolveInside(runDir, "REPORT.md"), "utf8");
  assert.match(report, /makes no efficacy, soundness, or performance claim/);
});

test("reported rows retain evidence/configuration identity without pooling", async () => {
  const runDir = runDirectory(resolveInside(testRoot, "initialization"), "unit-run");
  await writeTable(runDir, "candidate_agreement", [{
    ...identity({ evidence_grade: "empirical_shadow_agreement" }),
    tokens_evaluated: 4,
    candidate_correct_count: 3,
    top_token_agreement: 0.75,
  }]);
  const summary = await generateRunReport(runDir);
  assert.equal(summary.primary_metrics.candidate_agreement_by_rank.status, "available_as_reported_rows");
  assert.equal(summary.primary_metrics.candidate_agreement_by_rank.rows.length, 1);
  assert.equal(summary.primary_metrics.candidate_agreement_by_rank.rows[0].top_token_agreement, "0.75");
  assert.equal(summary.primary_metrics.rigorous_certification_by_rank.status, "unavailable");
});

test("canonical JSON is key-order deterministic and path escape is rejected", () => {
  assert.equal(canonicalJson({ b: 2, a: { d: 4, c: 3 } }), canonicalJson({ a: { c: 3, d: 4 }, b: 2 }));
  assert.throws(() => resolveInside(workDir, "..", "forbidden"), /escapes experiment root/);
});


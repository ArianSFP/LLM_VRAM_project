import assert from "node:assert/strict";
import { mkdir, readFile, rm } from "node:fs/promises";
import path from "node:path";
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

const experimentRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const scratchRoot = resolveInside(experimentRoot, "tmp", "reporting_scaffold_repl_tests");
const shaA = "a".repeat(64);
const shaB = "b".repeat(64);

function identity(overrides = {}) {
  return {
    run_id: "repl-run",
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

async function expectReject(promise, pattern) {
  try {
    await promise;
  } catch (error) {
    assert.match(error.message, pattern);
    return;
  }
  throw new Error(`Expected rejection matching ${pattern}`);
}

export async function runReportingScaffoldTests() {
  await rm(scratchRoot, { recursive: true, force: true });
  await mkdir(scratchRoot, { recursive: true });
  const passed = [];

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
  validateTableRow("token_certification_by_rank", identity());
  passed.push("evidence_grade_contract");

  assert.equal(REQUIRED_TABLE_NAMES.length, 36);
  for (const tableName of REQUIRED_TABLE_NAMES) {
    assert.deepEqual(TABLE_SCHEMAS[tableName].slice(0, ROW_IDENTITY_COLUMNS.length), ROW_IDENTITY_COLUMNS);
    assert.equal(new Set(TABLE_SCHEMAS[tableName]).size, TABLE_SCHEMAS[tableName].length);
  }
  passed.push("all_required_table_headers");

  assert.deepEqual(parseCsv('a,b\n"x,y","q""z"\n"line\nbreak",ok\n'), {
    columns: ["a", "b"],
    rows: [
      { a: "x,y", b: 'q"z' },
      { a: "line\nbreak", b: "ok" },
    ],
  });
  passed.push("csv_round_trip_cases");

  assertStrictCertificateDecision({
    certificate_slack: 0.01,
    certified: true,
    candidate_token_id: 7,
    exact_target_token_id: 7,
  });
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
  passed.push("strict_certificate_decision");

  const initWork = resolveInside(scratchRoot, "initialization");
  await mkdir(resolveInside(initWork, "runs"), { recursive: true });
  const initialized = await initialiseRun({
    workDir: initWork,
    runId: "repl-run",
    resolvedConfig: { bootstrap_seed: 19071991, ranks: [0, 2, 4, 8] },
    provenance: { evidence: "controlled_test" },
  });
  assert.equal(initialized.required_table_count, 36);
  for (const tableName of REQUIRED_TABLE_NAMES) {
    const text = await readFile(resolveInside(initialized.run_dir, "tables", `${tableName}.csv`), "utf8");
    assert.deepEqual(parseCsv(text).columns, TABLE_SCHEMAS[tableName]);
    assert.equal(parseCsv(text).rows.length, 0);
  }
  await expectReject(
    initialiseRun({
      workDir: initWork,
      runId: "repl-run",
      resolvedConfig: {},
      provenance: {},
    }),
    /already exists/,
  );
  passed.push("isolated_run_initialization");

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
  await expectReject(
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
    workDir: initWork,
    runId: "repl-run",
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
  passed.push("checkpoint_resume_determinism");

  const empty = await generateRunReport(initialized.run_dir);
  assert.equal(empty.data_availability, "no_measurement_rows");
  assert.equal(empty.primary_metrics.false_certificate_count.status, "unavailable");
  assert.equal("value" in empty.primary_metrics.false_certificate_count, false);
  assert.match(
    await readFile(resolveInside(initialized.run_dir, "REPORT.md"), "utf8"),
    /makes no efficacy, soundness, or performance claim/,
  );
  passed.push("unavailable_is_not_zero");

  await writeTable(initialized.run_dir, "candidate_agreement", [{
    ...identity({ evidence_grade: "empirical_shadow_agreement" }),
    tokens_evaluated: 4,
    candidate_correct_count: 3,
    top_token_agreement: 0.75,
  }]);
  const populated = await generateRunReport(initialized.run_dir);
  assert.equal(populated.primary_metrics.candidate_agreement_by_rank.status, "available_as_reported_rows");
  assert.equal(populated.primary_metrics.candidate_agreement_by_rank.rows.length, 1);
  assert.equal(populated.primary_metrics.candidate_agreement_by_rank.rows[0].top_token_agreement, "0.75");
  assert.equal(populated.primary_metrics.rigorous_certification_by_rank.status, "unavailable");
  passed.push("no_cross_configuration_pooling");

  assert.equal(
    canonicalJson({ b: 2, a: { d: 4, c: 3 } }),
    canonicalJson({ a: { c: 3, d: 4 }, b: 2 }),
  );
  assert.throws(() => resolveInside(experimentRoot, "..", "forbidden"), /escapes experiment root/);
  passed.push("canonicalisation_and_path_confinement");

  return {
    tests: passed.length,
    failures: 0,
    passed,
    scratch_root: scratchRoot,
  };
}


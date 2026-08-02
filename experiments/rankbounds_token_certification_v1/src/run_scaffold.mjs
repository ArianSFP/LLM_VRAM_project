import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import {
  REQUIRED_TABLE_NAMES,
  SCHEMA_VERSION,
  TABLE_SCHEMAS,
  validateTableRow,
} from "./reporting_schema.mjs";
import {
  atomicWriteJson,
  atomicWriteText,
  canonicalJson,
  encodeCsv,
  parseCsv,
  pathExists,
  readJson,
  resolveInside,
  sha256Canonical,
} from "./reporting_io.mjs";
import { mkdir } from "node:fs/promises";

export const RUN_SUBDIRECTORIES = Object.freeze([
  "tables",
  "plots",
  "checkpoints",
  "logs",
  "failures",
  "hard_cases",
]);

function validateRunId(runId) {
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(runId)) {
    throw new Error("run_id must contain only letters, digits, dot, underscore, or hyphen");
  }
  return runId;
}

export function runDirectory(workDir, runId) {
  validateRunId(runId);
  return resolveInside(workDir, "runs", runId);
}

export function initialSummary(runId) {
  return {
    schema_version: SCHEMA_VERSION,
    run_id: runId,
    status: "initialized",
    data_availability: "no_measurement_rows",
    warning: "Empty tables mean unavailable evidence, never a measured zero.",
    primary_metrics: {
      candidate_agreement_by_rank: { status: "unavailable", reason: "candidate_agreement.csv has no rows" },
      rigorous_certification_by_rank: { status: "unavailable", reason: "token_certification_by_rank.csv has no rows" },
      empirical_backend_certification_by_rank: { status: "unavailable", reason: "token_certification_by_rank.csv has no Grade-D rows" },
      false_certificate_count: { status: "unavailable", reason: "no run-scope soundness audit row" },
      first_certification_rank: { status: "unavailable", reason: "first_certification_rank.csv has no rows" },
      certificate_slack: { status: "unavailable", reason: "certificate_slack.csv has no rows" },
      cpu_repair_relay: { status: "unavailable", reason: "cpu_repair_relay.csv has no rows" },
    },
    table_inventory: Object.fromEntries(
      REQUIRED_TABLE_NAMES.map((name) => [name, { row_count: 0, status: "unavailable" }]),
    ),
  };
}

export async function initialiseRun({
  workDir,
  runId,
  resolvedConfig,
  provenance,
}) {
  validateRunId(runId);
  const target = runDirectory(workDir, runId);
  if (await pathExists(target)) {
    throw new Error(`Run already exists; use resume instead of overwriting: ${target}`);
  }

  for (const directory of RUN_SUBDIRECTORIES) {
    await mkdir(resolveInside(target, directory), { recursive: true });
  }
  const configDocument = {
    schema_version: SCHEMA_VERSION,
    run_id: runId,
    config: resolvedConfig,
  };
  const provenanceDocument = {
    schema_version: SCHEMA_VERSION,
    run_id: runId,
    provenance,
    resolved_config_sha256: sha256Canonical(configDocument),
  };
  await atomicWriteJson(resolveInside(target, "resolved_config.json"), configDocument);
  await atomicWriteJson(resolveInside(target, "provenance.json"), provenanceDocument);

  for (const tableName of REQUIRED_TABLE_NAMES) {
    await atomicWriteText(
      resolveInside(target, "tables", `${tableName}.csv`),
      encodeCsv(TABLE_SCHEMAS[tableName]),
    );
  }
  await atomicWriteJson(resolveInside(target, "summary.json"), initialSummary(runId));
  await atomicWriteText(
    resolveInside(target, "STATUS.md"),
    `# Run status\n\nRun \`${runId}\` is initialized. No measurement rows are available yet.\n\nEmpty required tables are not interpreted as zero-valued results.\n`,
  );
  await atomicWriteText(
    resolveInside(target, "REPORT.md"),
    `# Run report\n\nNo experimental measurements are available yet for run \`${runId}\`.\n\nThis placeholder makes no candidate-agreement, certification, soundness, or performance claim.\n`,
  );
  return {
    run_dir: target,
    resolved_config_sha256: provenanceDocument.resolved_config_sha256,
    required_table_count: REQUIRED_TABLE_NAMES.length,
  };
}

export async function readTable(runDir, tableName) {
  const expectedColumns = TABLE_SCHEMAS[tableName];
  if (!expectedColumns) throw new Error(`Unknown required table: ${tableName}`);
  const tablePath = resolveInside(runDir, "tables", `${tableName}.csv`);
  const parsed = parseCsv(await readFile(tablePath, "utf8"));
  if (canonicalJson(parsed.columns) !== canonicalJson(expectedColumns)) {
    throw new Error(`Header mismatch in ${tableName}.csv`);
  }
  parsed.rows.forEach((row) => validateTableRow(tableName, row));
  return parsed.rows;
}

export async function writeTable(runDir, tableName, rows) {
  if (!Array.isArray(rows)) throw new Error("rows must be an array");
  rows.forEach((row) => validateTableRow(tableName, row));
  await atomicWriteText(
    resolveInside(runDir, "tables", `${tableName}.csv`),
    encodeCsv(TABLE_SCHEMAS[tableName], rows),
  );
}

function checkpointBasePayload({
  runId,
  sequence,
  stage,
  configSha256,
  inputSha256,
  previousCheckpointSha256,
  state,
}) {
  return {
    schema_version: SCHEMA_VERSION,
    run_id: runId,
    sequence,
    stage,
    resolved_config_sha256: configSha256,
    input_sha256: inputSha256 ?? null,
    previous_checkpoint_sha256: previousCheckpointSha256 ?? null,
    state,
    state_sha256: sha256Canonical(state),
  };
}

async function checkpointFiles(runDir) {
  const directory = resolveInside(runDir, "checkpoints");
  const entries = await readdir(directory, { withFileTypes: true });
  return entries
    .filter((entry) => entry.isFile() && /^\d{6}-[A-Za-z0-9._-]+\.json$/.test(entry.name))
    .map((entry) => entry.name)
    .sort();
}

export async function validateCheckpointChain(runDir) {
  const names = await checkpointFiles(runDir);
  let previousDigest = null;
  let previousSequence = -1;
  const checkpoints = [];
  for (const name of names) {
    const checkpoint = await readJson(resolveInside(runDir, "checkpoints", name));
    const claimedDigest = checkpoint.checkpoint_sha256;
    const payload = { ...checkpoint };
    delete payload.checkpoint_sha256;
    const actualDigest = sha256Canonical(payload);
    if (claimedDigest !== actualDigest) throw new Error(`Checkpoint digest mismatch: ${name}`);
    if (checkpoint.state_sha256 !== sha256Canonical(checkpoint.state)) {
      throw new Error(`Checkpoint state digest mismatch: ${name}`);
    }
    if (checkpoint.previous_checkpoint_sha256 !== previousDigest) {
      throw new Error(`Checkpoint chain mismatch: ${name}`);
    }
    if (!Number.isSafeInteger(checkpoint.sequence) || checkpoint.sequence <= previousSequence) {
      throw new Error(`Checkpoint sequence is not strictly increasing: ${name}`);
    }
    previousSequence = checkpoint.sequence;
    previousDigest = claimedDigest;
    checkpoints.push(checkpoint);
  }
  return checkpoints;
}

export async function writeCheckpoint({
  runDir,
  sequence,
  stage,
  state,
  inputSha256 = null,
}) {
  if (!Number.isSafeInteger(sequence) || sequence < 0 || sequence > 999999) {
    throw new Error("checkpoint sequence must be an integer from 0 to 999999");
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(stage)) {
    throw new Error("checkpoint stage has unsafe characters");
  }
  if (inputSha256 !== null && !/^[0-9a-f]{64}$/.test(inputSha256)) {
    throw new Error("inputSha256 must be null or a lowercase SHA-256");
  }

  const config = await readJson(resolveInside(runDir, "resolved_config.json"));
  const configSha256 = sha256Canonical(config);
  const existing = await validateCheckpointChain(runDir);
  const previous = existing.at(-1) ?? null;
  if (previous && sequence <= previous.sequence) {
    const sameName = `${String(sequence).padStart(6, "0")}-${stage}.json`;
    const samePath = resolveInside(runDir, "checkpoints", sameName);
    if (await pathExists(samePath)) {
      const current = await readJson(samePath);
      const proposedPayload = checkpointBasePayload({
        runId: config.run_id,
        sequence,
        stage,
        configSha256,
        inputSha256,
        previousCheckpointSha256: current.previous_checkpoint_sha256,
        state,
      });
      const proposed = {
        ...proposedPayload,
        checkpoint_sha256: sha256Canonical(proposedPayload),
      };
      if (canonicalJson(proposed) === canonicalJson(current)) return current;
    }
    throw new Error("Checkpoint sequence reuse is non-deterministic or out of order");
  }

  const payload = checkpointBasePayload({
    runId: config.run_id,
    sequence,
    stage,
    configSha256,
    inputSha256,
    previousCheckpointSha256: previous?.checkpoint_sha256 ?? null,
    state,
  });
  const checkpoint = {
    ...payload,
    checkpoint_sha256: sha256Canonical(payload),
  };
  const name = `${String(sequence).padStart(6, "0")}-${stage}.json`;
  await atomicWriteJson(resolveInside(runDir, "checkpoints", name), checkpoint);
  return checkpoint;
}

export async function resumeRun({
  workDir,
  runId,
  expectedConfigSha256 = null,
  expectedInputSha256 = null,
}) {
  const target = runDirectory(workDir, runId);
  const config = await readJson(resolveInside(target, "resolved_config.json"));
  const configSha256 = sha256Canonical(config);
  if (expectedConfigSha256 !== null && configSha256 !== expectedConfigSha256) {
    throw new Error("Resolved configuration digest differs from resume expectation");
  }
  const checkpoints = await validateCheckpointChain(target);
  const latest = checkpoints.at(-1) ?? null;
  if (
    expectedInputSha256 !== null
    && latest !== null
    && latest.input_sha256 !== expectedInputSha256
  ) {
    throw new Error("Checkpoint input digest differs from resume expectation");
  }
  return {
    schema_version: SCHEMA_VERSION,
    run_id: runId,
    run_dir: target,
    resolved_config_sha256: configSha256,
    checkpoint_count: checkpoints.length,
    resume_status: latest ? "checkpoint_available" : "initialized_no_checkpoint",
    latest_checkpoint: latest,
  };
}

export function assertResumeStateMatches(uninterruptedState, resumedState) {
  const uninterrupted = sha256Canonical(uninterruptedState);
  const resumed = sha256Canonical(resumedState);
  if (uninterrupted !== resumed) {
    throw new Error(`Resume determinism failure: uninterrupted=${uninterrupted}, resumed=${resumed}`);
  }
  return uninterrupted;
}

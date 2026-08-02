#!/usr/bin/env node
import { resumeRun } from "../src/run_scaffold.mjs";

function parseArguments(argv) {
  const parsed = {};
  for (let index = 0; index < argv.length; index += 2) {
    const key = argv[index];
    const value = argv[index + 1];
    if (!key?.startsWith("--") || value === undefined) {
      throw new Error("Expected named argument/value pairs");
    }
    parsed[key.slice(2)] = value;
  }
  if (!parsed["work-dir"] || !parsed["run-id"]) {
    throw new Error("Both --work-dir and --run-id are required");
  }
  return parsed;
}

try {
  const args = parseArguments(process.argv.slice(2));
  const result = await resumeRun({
    workDir: args["work-dir"],
    runId: args["run-id"],
    expectedConfigSha256: args["expected-config-sha256"] ?? null,
    expectedInputSha256: args["expected-input-sha256"] ?? null,
  });
  process.stdout.write(`${JSON.stringify(result)}\n`);
} catch (error) {
  process.stderr.write(`resume_experiment failed: ${error.message}\n`);
  process.exitCode = 1;
}


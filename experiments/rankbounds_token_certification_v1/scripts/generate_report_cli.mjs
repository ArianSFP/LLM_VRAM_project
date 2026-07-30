#!/usr/bin/env node
import { generateRunReport } from "../src/report_generator.mjs";
import { runDirectory } from "../src/run_scaffold.mjs";

function parseArguments(argv) {
  const parsed = {};
  for (let index = 0; index < argv.length; index += 2) {
    const key = argv[index];
    const value = argv[index + 1];
    if (!key?.startsWith("--") || value === undefined) {
      throw new Error("Expected --work-dir PATH --run-id ID");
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
  const runDir = runDirectory(args["work-dir"], args["run-id"]);
  const summary = await generateRunReport(runDir);
  process.stdout.write(`${JSON.stringify({
    run_id: summary.run_id,
    status: summary.status,
    data_availability: summary.data_availability,
    report: `${runDir}\\REPORT.md`,
    summary: `${runDir}\\summary.json`,
  })}\n`);
} catch (error) {
  process.stderr.write(`generate_report failed: ${error.message}\n`);
  process.exitCode = 1;
}


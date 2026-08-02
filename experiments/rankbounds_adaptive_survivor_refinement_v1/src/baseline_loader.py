"""Authenticate and reproduce the preceding candidate-major baseline.

Only aggregate, content-addressed source artifacts are opened.  No trace
payload, target token, target logits, or test tensor is accessed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping


SCHEMA = "rankbounds-adaptive-survivor-baseline-v1"
SOURCE_BRANCH = "agent/rankbounds-candidate-major-direct-pair-v1"
SOURCE_COMMIT = "2258680e8fe888429012ff5741b54bef45ef2144"
SOURCE_RESULT_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_SHA256 = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"
SOURCE_RELATIVE = Path("experiments/rankbounds_candidate_major_direct_pair_v1")


INPUTS: dict[str, tuple[str, str]] = {
    "baseline": (
        "artifacts/baseline_reproduction.json",
        "17d89c922804db69c24283a0f2f71896706128fe7b31da62f3a7433206463787",
    ),
    "validation": (
        "runs/validation/summary.json",
        "66e216ef4a647f0d33e5a7dea21fc940ee21e4eaca75471280ac0814ab92ad99",
    ),
    "direct_d": (
        "runs/validation_survivor_direct_d/summary.json",
        "95765766bd475f5240dfa8a2d35e9a8444928e5ef0e5e7959ad78990d00fe417",
    ),
    "model": (
        "provenance/model_verification.json",
        "d4e9a0fd8570bf4a658a39e12dba0b7e11e64a240943fff9db802561333b7a34",
    ),
    "split": (
        "config/split_manifest.json",
        "60f019f5ffbdf3d5b38aacac1a95e5ec2dfce5e235928d1c6d7f4bffef25a7c6",
    ),
}


class BaselineAuthenticationError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BaselineAuthenticationError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, canonical_json(value))


def git(repo: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *arguments],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode:
        raise BaselineAuthenticationError(
            f"git {' '.join(arguments)} failed: {result.stderr.strip()}"
        )
    return result


def authenticate_source(repo: Path, source_dir: Path) -> dict[str, Any]:
    resolved = git(repo, "rev-parse", SOURCE_BRANCH).stdout.strip()
    require(resolved == SOURCE_COMMIT, "source branch commit differs")
    require(source_dir.resolve() == (repo / SOURCE_RELATIVE).resolve(), "source path differs")
    require(source_dir.is_dir(), "source directory is missing")
    tracked = git(
        repo,
        "diff",
        "--quiet",
        SOURCE_COMMIT,
        "--",
        SOURCE_RELATIVE.as_posix(),
        check=False,
    )
    require(tracked.returncode == 0, "tracked source experiment differs from source commit")
    return {
        "source_branch": SOURCE_BRANCH,
        "source_commit": resolved,
        "source_tree": git(
            repo, "rev-parse", f"{SOURCE_COMMIT}:{SOURCE_RELATIVE.as_posix()}"
        ).stdout.strip(),
        "tracked_source_clean": True,
    }


def load_inputs(source_dir: Path) -> tuple[dict[str, Mapping[str, Any]], list[dict[str, Any]]]:
    values: dict[str, Mapping[str, Any]] = {}
    provenance: list[dict[str, Any]] = []
    source_root = source_dir.resolve()
    for name, (relative, expected_sha) in INPUTS.items():
        path = (source_root / relative).resolve(strict=True)
        require(source_root in path.parents, f"source path escapes root: {relative}")
        observed = sha256_file(path)
        require(observed == expected_sha, f"source hash differs: {relative}")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        require(isinstance(data, dict), f"source JSON is not an object: {relative}")
        values[name] = data
        provenance.append(
            {
                "name": name,
                "relative_path": relative,
                "bytes": path.stat().st_size,
                "sha256": observed,
                "access": "authenticated_aggregate_source_artifact",
                "test_payload": False,
            }
        )
    return values, provenance


def _source_fact(payload: Mapping[str, Any], metric: str) -> Mapping[str, Any]:
    matches = [row for row in payload.get("facts", []) if row.get("metric") == metric]
    require(len(matches) == 1, f"source fact is missing or duplicated: {metric}")
    require(matches[0].get("status") == "pass", f"source fact failed: {metric}")
    return matches[0]


def _width(summary: Mapping[str, Any], width: int) -> Mapping[str, Any]:
    matches = [row for row in summary.get("width_summaries", []) if row.get("block_width") == width]
    require(len(matches) == 1, f"width summary is missing or duplicated: {width}")
    return matches[0]


def _fact(metric: str, expected: Any, observed: Any, source: str) -> dict[str, Any]:
    require(observed == expected, f"baseline mismatch for {metric}: {observed!r} != {expected!r}")
    return {
        "metric": metric,
        "expected": expected,
        "observed": observed,
        "status": "pass",
        "source": source,
        "evidence_grade": "authenticated_source_result",
    }


def reproduce(values: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    baseline = values["baseline"]
    validation = values["validation"]
    cascade = values["direct_d"]
    model = values["model"]
    split = values["split"]

    require(baseline.get("schema") == "rankbounds-candidate-major-baseline-v1", "baseline schema differs")
    require(baseline.get("status") == "pass" and baseline.get("facts_failed") == 0, "source baseline failed")
    require(validation.get("schema") == "rankbounds-candidate-major-genuine-stage-v1", "validation schema differs")
    require(validation.get("status") == "complete", "validation run is incomplete")
    require(cascade.get("schema") == "rankbounds-candidate-major-survivor-cascade-v1", "cascade schema differs")
    require(cascade.get("status") == "complete", "direct-D cascade is incomplete")
    require(model.get("schema") == "rankbounds-candidate-major-model-verification-v1", "model schema differs")
    require(model.get("status") == "verified", "model verification did not pass")
    require(split.get("schema") == "rankbounds-candidate-major-split-access-v1", "split schema differs")
    require(
        baseline.get("model_sha256") == validation.get("model_sha256") == cascade.get("model_sha256") == model.get("sha256") == MODEL_SHA256,
        "model SHA chain differs",
    )
    require(baseline.get("trace_sha256") == TRACE_SHA256, "trace SHA differs")
    require(validation.get("source_commit") == cascade.get("source_commit") == SOURCE_RESULT_COMMIT, "source result commit chain differs")
    require(all(model.get("checks", {}).values()), "one or more model checks failed")
    require(
        model.get("geometry")
        == {
            "expert_intermediate_width": 512,
            "experts": 256,
            "layers": 40,
            "residual_width": 2048,
            "selected_experts": 8,
        },
        "model geometry differs",
    )
    require(model.get("final_down_logical_shape") == [2048, 512], "final-down shape differs")
    require(model.get("folded_output_shape") == [248320, 2048], "folded output shape differs")

    corpus = _source_fact(baseline, "corpus_counts")["observed"]
    split_observed = {
        key: {"sequences": int(split[key]["sequences"]), "positions": int(split[key]["positions"])}
        for key in ("train", "validation", "test")
    }
    facts = [
        _fact(
            "corpus_counts",
            {
                "train": {"sequences": 8, "positions": 64},
                "validation": {"sequences": 4, "positions": 32},
                "test": {"sequences": 4, "positions": 32},
            },
            split_observed,
            "config/split_manifest.json",
        ),
        _fact("whole_sequence_split_isolation", 0, int(split["whole_sequence_overlap"]), "config/split_manifest.json"),
        _fact(
            "test_split_closed",
            {"authorized": False, "opened": False, "payload_reads": 0},
            {
                "authorized": bool(split["test_authorized"]),
                "opened": bool(split["test_opened"]),
                "payload_reads": int(split["test_payload_reads"]),
            },
            "config/split_manifest.json",
        ),
        _fact(
            "validation_candidate_agreement",
            {"correct": 31, "positions": 32, "rate": 0.96875},
            {
                "correct": _source_fact(baseline, "rank_zero_candidate_correctness_validation")["observed"]["correct"],
                "positions": int(validation["positions"]),
                "rate": float(validation["candidate_agreement"]),
            },
            "artifacts/baseline_reproduction.json + runs/validation/summary.json",
        ),
    ]
    # Defensively ensure the source's independently authenticated corpus agrees.
    require(corpus == facts[0]["observed"], "source baseline corpus and split manifest differ")

    expectations = {
        512: (2, 9.0, 269.65, 3532, 11_919_328.0, 8_847_360, 20_766_688.0),
        256: (2, 8.5, 263.55, 3052, 19_865_536.0, 8_650_752, 28_516_288.0),
        128: (2, 7.5, 251.45, 2600, 35_757_952.0, 8_257_536, 44_015_488.0),
        64: (2, 7.5, 237.89999999999998, 2137, 67_542_784.0, 7_798_784, 75_341_568.0),
        32: (3, 7.0, 196.15, 1592, 131_112_448.0, 6_455_296, 137_567_744.0),
        1: (14, 1.0, 11.599999999999994, 44, 4_072_431_616.0, 393_216, 4_072_824_832.0),
    }
    for width, expected in expectations.items():
        row = _width(validation, width)
        observed = (
            int(row["certificates"]),
            float(row["survivor_p50"]),
            float(row["survivor_p95"]),
            int(row["survivor_max"]),
            float(row["median_logical_bytes"]),
            int(row["modeled_p95_D6_page_bytes"]),
            float(row["modeled_p95_coarse_plus_D6_bytes"]),
        )
        facts.append(_fact(f"width_{width}_coarse_screen", expected, observed, "runs/validation/summary.json"))

    stage_counts = cascade["token_first_successful_stage_counts"]
    facts.extend(
        [
            _fact(
                "width_32_direct_d_cascade",
                {
                    "D0": 3,
                    "D4": 26,
                    "D6": 2,
                    "DEXACT": 0,
                    "conditional": 1.0,
                    "unconditional": 0.96875,
                    "exact_fallback": 0.03125,
                    "unresolved_correct": 0,
                },
                {
                    "D0": int(stage_counts["D0"]),
                    "D4": int(stage_counts["D4"]),
                    "D6": int(stage_counts["D6"]),
                    "DEXACT": int(stage_counts["DEXACT"]),
                    "conditional": float(cascade["conditional_certificate_rate"]),
                    "unconditional": float(cascade["unconditional_certificate_rate"]),
                    "exact_fallback": float(cascade["exact_D_fallback_rate"]),
                    "unresolved_correct": int(cascade["unresolved_after_exact_D_correct_candidates"]),
                },
                "runs/validation_survivor_direct_d/summary.json",
            ),
            _fact(
                "width_32_complete_proof_traffic",
                {"median": 131_127_232.0, "p95": 131_526_716.8},
                {
                    "median": float(cascade["median_runtime_logical_bytes"]),
                    "p95": float(cascade["p95_runtime_logical_bytes"]),
                },
                "runs/validation_survivor_direct_d/summary.json",
            ),
            _fact(
                "containment_failures",
                0,
                int(validation["containment_failures"]) + int(cascade["containment_failures"]),
                "authenticated source validation summaries",
            ),
            _fact(
                "false_certificates",
                0,
                int(validation["false_certificates"]) + int(cascade["false_certificates"]),
                "authenticated source validation summaries",
            ),
        ]
    )
    return facts


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["run_id", "source_commit", "split", "metric", "expected", "observed", "status", "evidence_grade", "source", "test_opened"]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "run_id": "baseline_reproduction",
                    "source_commit": SOURCE_COMMIT,
                    "split": "train_validation_aggregate",
                    "metric": row["metric"],
                    "expected": json.dumps(row["expected"], sort_keys=True, separators=(",", ":")),
                    "observed": json.dumps(row["observed"], sort_keys=True, separators=(",", ":")),
                    "status": row["status"],
                    "evidence_grade": row["evidence_grade"],
                    "source": row["source"],
                    "test_opened": False,
                }
            )
    os.replace(temporary, path)


def run(repo: Path, work_dir: Path) -> dict[str, Any]:
    repo = repo.resolve(strict=True)
    work = work_dir.resolve(strict=True)
    source = repo / SOURCE_RELATIVE
    source_auth = authenticate_source(repo, source)
    values, input_provenance = load_inputs(source)
    facts = reproduce(values)
    result = {
        "schema": SCHEMA,
        "status": "pass",
        "authentication_kind": "content_addressed_source_aggregate_reproduction",
        "independent_numerical_rerun": False,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "source_result_commit": SOURCE_RESULT_COMMIT,
        "model_sha256": MODEL_SHA256,
        "trace_sha256": TRACE_SHA256,
        "train": {"sequences": 8, "positions": 64},
        "validation": {"sequences": 4, "positions": 32},
        "test": {"sequences": 4, "positions": 32, "opened": False, "payload_reads": 0},
        "facts_passed": len(facts),
        "facts_failed": 0,
        "facts": facts,
        "source_authentication": source_auth,
        "inputs": input_provenance,
    }
    artifact = work / "artifacts" / "baseline_reproduction.json"
    run_dir = work / "runs" / "baseline_reproduction"
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    atomic_json(artifact, result)
    atomic_json(run_dir / "summary.json", result)
    atomic_json(
        run_dir / "resolved_config.json",
        {
            "schema": "rankbounds-adaptive-baseline-config-v1",
            "source_branch": SOURCE_BRANCH,
            "source_commit": SOURCE_COMMIT,
            "input_allowlist": sorted(relative for relative, _ in INPUTS.values()),
            "test_opened": False,
        },
    )
    atomic_json(
        run_dir / "provenance.json",
        {
            "schema": "rankbounds-adaptive-baseline-provenance-v1",
            "source_authentication": source_auth,
            "inputs": input_provenance,
            "test_payload_files_read": 0,
        },
    )
    write_csv(run_dir / "tables" / "baseline_metrics.csv", facts)
    write_csv(run_dir / "tables" / "baseline_reproduction.csv", facts)
    status = "# Baseline reproduction\n\nPASS — all 14 predeclared source facts authenticated; test payload remained unopened.\n"
    report = (
        "# Baseline reproduction report\n\n"
        "The content-addressed source baseline reproduced 14/14 required facts. "
        "This is source-result authentication, not an independent numerical rerun. "
        "No test trace payload was opened.\n"
    )
    atomic_text(run_dir / "STATUS.md", status)
    atomic_text(run_dir / "REPORT.md", report)
    for child in ("plots", "checkpoints", "logs", "failures"):
        atomic_text(run_dir / child / "README.md", "No artifact required for this authenticated baseline stage.\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.repo_root, args.work_dir)
    print(json.dumps({"status": result["status"], "facts_passed": result["facts_passed"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

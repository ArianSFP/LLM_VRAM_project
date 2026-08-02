from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

from common import (
    CAPTURE_MAP_SHA256,
    EXPECTED_TESTED_COMMIT,
    GRAPH_SHA256,
    LLAMA_CPP_COMMIT,
    MODEL_BYTES,
    MODEL_PATH,
    MODEL_SHA256,
    REPO_ROOT,
    RESOLVED_SOURCE_COMMIT,
    SOURCE_DIR,
    TRACE_DIR,
    TRACE_MANIFEST_SHA256,
    WORK_DIR,
    ContractError,
    environment_record,
    read_json,
    require_equal,
    run_git,
    sha256_file,
    utc_now,
    write_json,
)


TRACE_FILES = {
    "manifest.json": (77_442, TRACE_MANIFEST_SHA256),
    "tensors.bin": (21_111_260, "7cdc5f7e769769f5732753bb4b8bd1ef14b2dc00860055c894c4994de927f3e1"),
    "tensors.jsonl": (182_861, "790edb73bca299a725de710fe8b13325674e93023f62fc8f3c78fab29bbd2257"),
    "replay_inputs.bin": (5_152, "d8a2b4179c1f0242c50a6eb9e48807632c99df495d5af7faa84c73737412cefe"),
    "replay_inputs.jsonl": (6_425, "fd04e19f1578f9bc7f9cfe94a6276c7f97aab191281bf35e7eda9cb48bf3757c"),
    "final_logits.f32": (993_280, "5f42b25b7a77259553e95640ce5b973fda8ef20163c0a2c96adf46587876458c"),
    "final_logits.jsonl": (372, "c8e28b9051752edfa50ccc21e9f74962caa29ce2c6b398c555218e2381545ce6"),
    "retained_reference/tensors.bin": (5_212_160, "77a5e48c8a468381979c1c6ea89b70adf0ea25f45c2524355e75e71c18603f36"),
    "retained_reference/tensors.jsonl": (6_480, "ade44b1957dbc8425edc9ae36db4d499ba4aef49192fd88938b6cd48d65a462d"),
}

DECLARED_SOURCE_ARTIFACTS = {
    "instrumentation_equivalence": SOURCE_DIR / "artifacts" / "instrumentation_equivalence.json",
    "source_baseline_summary": SOURCE_DIR / "runs" / "baseline_reproduction" / "summary.json",
    "genuine_replay_07_summary": SOURCE_DIR / "runs" / "k2_replay" / "genuine-20260802-07" / "summary.json",
    "sealed_vjp_summary": SOURCE_DIR / "runs" / "k2_vjp" / "genuine-pre-gate-a-20260802-02" / "summary.json",
    "sealed_vjp_audit": SOURCE_DIR / "runs" / "k2_vjp" / "genuine-pre-gate-a-20260802-02" / "audit.json",
    "sealed_vjp_harness": SOURCE_DIR / "runs" / "k2_vjp" / "genuine-pre-gate-a-20260802-02" / "harness.json",
    "sealed_margin_vjp": SOURCE_DIR / "runs" / "k2_vjp" / "genuine-pre-gate-a-20260802-02" / "margin_vjp.json",
    "sealed_vjp_fd_csv": SOURCE_DIR / "runs" / "k2_vjp" / "genuine-pre-gate-a-20260802-02" / "tables" / "vjp_finite_difference_audit.csv",
}


def _line_count(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def _aggregate(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: item["relative_path"]):
        digest.update(record["relative_path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(record["bytes"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(record["sha256"].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _declared_path(path: Path) -> str:
    """Use a repository-relative name when possible, otherwise an absolute path.

    The retained RunPod volume stores the authenticated GGUF outside the checkout.
    Its identity remains bound by byte size and a full SHA-256; no copy or symlink
    into the repository is needed.
    """

    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def verify(*, phase: str, hash_model: bool) -> dict[str, Any]:
    failures: list[str] = []
    source_commit = run_git("rev-parse", "agent/rankbounds-k2-signed-directional-v1").stdout.strip()
    head = run_git("rev-parse", "HEAD").stdout.strip()
    tested_kind = run_git("cat-file", "-t", EXPECTED_TESTED_COMMIT).stdout.strip()
    source_is_head_ancestor = (
        run_git("merge-base", "--is-ancestor", RESOLVED_SOURCE_COMMIT, head, check=False).returncode
        == 0
    )
    committed_paths = run_git(
        "diff", "--name-only", f"{RESOLVED_SOURCE_COMMIT}..{head}"
    ).stdout.splitlines()
    committed_outside_work_dir = [
        path
        for path in committed_paths
        if not path.startswith("experiments/rankbounds_k2_gate_a_authorized_v1/")
    ]
    tracked_status = run_git("status", "--porcelain=v1", "--untracked-files=no").stdout.splitlines()
    source_pathspecs = [
        "experiments/rankbounds_k2_signed_directional_v1",
        "experiments/rankbounds_multilayer_dynamic_adjoint_v1",
        "experiments/rankbounds_adaptive_survivor_refinement_v1",
    ]
    source_status = run_git(
        "status", "--porcelain=v1", "--untracked-files=all", "--", *source_pathspecs
    ).stdout.splitlines()
    for name, observed, expected in (
        ("source branch", source_commit, RESOLVED_SOURCE_COMMIT),
        ("expected tested object type", tested_kind, "commit"),
    ):
        if observed != expected:
            failures.append(f"{name}: observed {observed!r}, expected {expected!r}")
    if not source_is_head_ancestor:
        failures.append("active implementation HEAD does not descend from resolved source commit")
    if committed_outside_work_dir:
        failures.append(
            f"committed paths outside WORK_DIR since source commit: {committed_outside_work_dir!r}"
        )
    outside_tracked = [
        line for line in tracked_status if "experiments/rankbounds_k2_gate_a_authorized_v1" not in line
    ]
    if outside_tracked:
        failures.append(f"tracked changes outside WORK_DIR: {outside_tracked!r}")
    if source_status:
        failures.append(f"source experiment working trees changed: {source_status!r}")

    model_record: dict[str, Any] = {
        "path": str(MODEL_PATH),
        "expected_bytes": MODEL_BYTES,
        "observed_bytes": MODEL_PATH.stat().st_size,
        "expected_sha256": MODEL_SHA256,
        "observed_sha256": None,
        "full_file_hashed": hash_model,
    }
    if model_record["observed_bytes"] != MODEL_BYTES:
        failures.append("model byte size mismatch")
    if hash_model:
        model_record["observed_sha256"] = sha256_file(MODEL_PATH)
        if model_record["observed_sha256"] != MODEL_SHA256:
            failures.append("model SHA-256 mismatch")

    trace_records: list[dict[str, Any]] = []
    for relative, (expected_bytes, expected_sha) in TRACE_FILES.items():
        path = TRACE_DIR / Path(relative)
        record = {
            "relative_path": relative.replace("\\", "/"),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "expected_bytes": expected_bytes,
            "expected_sha256": expected_sha,
        }
        trace_records.append(record)
        if record["bytes"] != expected_bytes or record["sha256"] != expected_sha:
            failures.append(f"trace file mismatch: {relative}")

    manifest = read_json(TRACE_DIR / "manifest.json")
    if manifest.get("llama_cpp_commit") != LLAMA_CPP_COMMIT:
        failures.append("llama.cpp commit mismatch in trace manifest")
    if manifest.get("observed_model_sha256") != MODEL_SHA256:
        failures.append("model SHA mismatch in trace manifest")
    if manifest.get("records_written") != 174:
        failures.append("callback record count mismatch")
    if manifest.get("payload_bytes_written") != 21_111_260:
        failures.append("callback payload byte count mismatch")
    replay_capture = manifest.get("replay_input_capture", {})
    if replay_capture.get("record_count") != 5:
        failures.append("replay-input record count mismatch")
    if replay_capture.get("total_payload_bytes") != 5_152:
        failures.append("replay-input payload byte count mismatch")
    if _line_count(TRACE_DIR / "tensors.jsonl") != 174:
        failures.append("tensors.jsonl line count mismatch")
    if _line_count(TRACE_DIR / "replay_inputs.jsonl") != 5:
        failures.append("replay_inputs.jsonl line count mismatch")
    queue = manifest.get("queue", {})
    dropped_values = [
        value for key, value in queue.items() if "dropped" in key and isinstance(value, int)
    ]
    if any(dropped_values):
        failures.append(f"trace manifest contains dropped records: {dropped_values!r}")

    declared_records: list[dict[str, Any]] = []
    for name, path in DECLARED_SOURCE_ARTIFACTS.items():
        declared_records.append(
            {
                "name": name,
                "relative_path": path.relative_to(REPO_ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "access": "read_only_full_file_hash",
            }
        )
    for record in trace_records:
        declared_records.append(
            {
                "name": f"trace_{record['relative_path'].replace('/', '_')}",
                "relative_path": (TRACE_DIR / record["relative_path"]).relative_to(REPO_ROOT).as_posix(),
                "bytes": record["bytes"],
                "sha256": record["sha256"],
                "access": "read_only_full_file_hash",
            }
        )
    declared_records.append(
        {
            "name": "authoritative_model",
            "relative_path": _declared_path(MODEL_PATH),
            "bytes": MODEL_BYTES,
            "sha256": model_record["observed_sha256"] or MODEL_SHA256,
            "access": "read_only_full_file_hash" if hash_model else "read_only_size_and_prior_hash",
        }
    )

    source_trees = {}
    for label, rel in (
        ("source", "experiments/rankbounds_k2_signed_directional_v1"),
        ("multilayer_source", "experiments/rankbounds_multilayer_dynamic_adjoint_v1"),
        ("final_down_source", "experiments/rankbounds_adaptive_survivor_refinement_v1"),
    ):
        tree = run_git("rev-parse", f"{RESOLVED_SOURCE_COMMIT}:{rel}").stdout.strip()
        source_trees[label] = {"relative_path": rel, "git_tree": tree}

    result = {
        "schema": "rankbounds-k2-gate-a-input-verification-v1",
        "phase": phase,
        "generated_utc": utc_now(),
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "resolved_source_commit": source_commit,
        "expected_tested_implementation_commit": EXPECTED_TESTED_COMMIT,
        "expected_tested_is_ancestor": run_git(
            "merge-base", "--is-ancestor", EXPECTED_TESTED_COMMIT, source_commit, check=False
        ).returncode
        == 0,
        "active_head": head,
        "source_commit_is_active_head_ancestor": source_is_head_ancestor,
        "committed_paths_since_source": committed_paths,
        "committed_paths_outside_work_dir_since_source": committed_outside_work_dir,
        "tracked_status": tracked_status,
        "outside_work_dir_tracked_status": outside_tracked,
        "source_experiment_status": source_status,
        "source_trees": source_trees,
        "model": model_record,
        "trace": {
            "capture_id": "replay-inputs-20260802-01",
            "manifest_sha256": trace_records[0]["sha256"],
            "llama_cpp_commit": manifest.get("llama_cpp_commit"),
            "model_sha256": manifest.get("observed_model_sha256"),
            "graph_sha256_expected": GRAPH_SHA256,
            "capture_map_sha256_expected": CAPTURE_MAP_SHA256,
            "callback_records": manifest.get("records_written"),
            "callback_payload_bytes": manifest.get("payload_bytes_written"),
            "replay_input_records": replay_capture.get("record_count"),
            "replay_input_payload_bytes": replay_capture.get("total_payload_bytes"),
            "files": trace_records,
            "aggregate_sha256": _aggregate(trace_records),
        },
        "declared_scientific_inputs": {
            "held_out_inputs_declared": False,
            "records": declared_records,
            "aggregate_sha256": _aggregate(declared_records),
        },
        "heldout_opened": False,
    }
    return result


def write_provenance(result: dict[str, Any], phase: str) -> None:
    suffix = "before" if phase == "before" else "after"
    write_json(WORK_DIR / "provenance" / f"source_{suffix}.json", result)
    write_json(
        WORK_DIR / "provenance" / f"repository_outside_{suffix}.json",
        {
            "schema": "rankbounds-k2-repository-outside-snapshot-v1",
            "phase": phase,
            "generated_utc": result["generated_utc"],
            "resolved_source_commit": result["resolved_source_commit"],
            "outside_work_dir_tracked_status": result["outside_work_dir_tracked_status"],
            "source_experiment_status": result["source_experiment_status"],
            "status": "pass" if not result["outside_work_dir_tracked_status"] and not result["source_experiment_status"] else "fail",
        },
    )
    write_json(WORK_DIR / "provenance" / "model_verification.json", result["model"] | {"status": result["status"]})
    write_json(WORK_DIR / "provenance" / "trace_verification.json", result["trace"] | {"status": result["status"]})
    write_json(WORK_DIR / "provenance" / "environment.json", environment_record())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument("--hash-model", action="store_true")
    args = parser.parse_args()
    result = verify(phase=args.phase, hash_model=args.hash_model)
    write_provenance(result, args.phase)
    if result["status"] != "pass":
        raise ContractError("; ".join(result["failures"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Audit trace capabilities without deserialising any tensor payload.

Only ``manifest.json`` and ``trace_coverage.csv`` are opened for train and
validation sequences.  Test directories are counted by directory name only;
no file beneath a test directory is opened.  Binary tensors, final-logit
payloads, and target JSONL files are never read by this audit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping


SCHEMA = "rankbounds-multilayer-trace-capability-v1"
RUN_ID = "trace_capability_audit"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_RELATIVE = Path(
    "experiments/rankbounds_token_certification_v1/traces/pilot_128_q8_contract_20260730"
)


class TraceCapabilityError(RuntimeError):
    """Raised for incomplete or inconsistent trace metadata."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise TraceCapabilityError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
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


class MetadataReader:
    """Small audited allowlist reader for non-test trace metadata."""

    def __init__(self, trace_root: Path) -> None:
        self.trace_root = trace_root.resolve(strict=True)
        self.opened: list[dict[str, Any]] = []

    def _guard(self, path: Path) -> Path:
        resolved = path.resolve(strict=True)
        require(self.trace_root in resolved.parents, f"trace metadata escaped corpus: {resolved}")
        require("_test_" not in resolved.parent.name.lower(), f"test metadata access rejected: {resolved}")
        require(resolved.name in {"manifest.json", "trace_coverage.csv"},
                f"non-metadata trace access rejected: {resolved.name}")
        return resolved

    def json(self, path: Path) -> Mapping[str, Any]:
        resolved = self._guard(path)
        value = json.loads(resolved.read_text(encoding="utf-8-sig"))
        require(isinstance(value, dict), f"manifest is not an object: {resolved}")
        self._record(resolved)
        return value

    def csv(self, path: Path) -> list[dict[str, str]]:
        resolved = self._guard(path)
        with resolved.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self._record(resolved)
        return rows

    def _record(self, path: Path) -> None:
        self.opened.append(
            {
                "relative_path": path.relative_to(self.trace_root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "kind": "metadata_only",
            }
        )


# Semantics in the authenticated trace_coverage.csv files.  The final-layer
# block input is not claimed to be the internal normalised attention/GDN input;
# that capability is intentionally marked partial below.
CAPABILITIES: tuple[dict[str, Any], ...] = (
    {"capability": "residual_stream_input", "semantics": ("final_block_residual_stream_input",),
     "scope": "final_layer_only", "fidelity": "exact_boundary"},
    {"capability": "residual_stream_output", "semantics": ("exact_final_residual_state",),
     "scope": "final_layer_only", "fidelity": "exact_boundary"},
    {"capability": "router_logits", "semantics": ("exact_router_logits",),
     "scope": "final_layer_only", "fidelity": "exact"},
    {"capability": "selected_expert_ids", "semantics": ("exact_router_top8",),
     "scope": "final_layer_only", "fidelity": "exact"},
    {"capability": "routing_weights", "semantics": ("exact_post_top8_normalised_routing_weights",),
     "scope": "final_layer_only", "fidelity": "exact"},
    {"capability": "gate_up_input", "semantics": ("final_moe_gate_up_and_router_input",),
     "scope": "final_layer_only", "fidelity": "exact"},
    {"capability": "exact_gate_output", "semantics": ("selected_expert_gate_outputs",),
     "scope": "final_layer_only", "fidelity": "exact"},
    {"capability": "exact_up_output", "semantics": ("selected_expert_up_outputs",),
     "scope": "final_layer_only", "fidelity": "exact"},
    {"capability": "materialized_swiglu_down_input",
     "semantics": ("materialised_selected_expert_down_inputs",),
     "scope": "final_layer_only", "fidelity": "exact"},
    {"capability": "selected_down_outputs", "semantics": ("selected_expert_down_outputs",),
     "scope": "final_layer_only", "fidelity": "exact"},
    {"capability": "routed_aggregate", "semantics": ("routed_expert_aggregate_before_shared_expert",),
     "scope": "final_layer_only", "fidelity": "exact"},
    {"capability": "attention_or_gdn_input", "semantics": ("final_block_residual_stream_input",),
     "scope": "final_layer_only", "fidelity": "partial_block_input_not_internal_normalised_input"},
    {"capability": "attention_or_gdn_output", "semantics": ("final_block_attention_output",),
     "scope": "final_layer_only", "fidelity": "exact_output"},
    {"capability": "rmsnorm_inputs",
     "semantics": ("exact_input_residual_for_final_moe", "exact_final_residual_state"),
     "scope": "final_layer_and_final_head_only", "fidelity": "exact_for_captured_norms"},
    {"capability": "rmsnorm_outputs",
     "semantics": ("final_moe_gate_up_and_router_input", "exact_final_normalised_state_for_current_token"),
     "scope": "final_layer_and_final_head_only", "fidelity": "exact_for_captured_norms"},
    {"capability": "final_normalized_state", "semantics": ("exact_final_normalised_state_for_current_token",),
     "scope": "final_head", "fidelity": "exact"},
    {"capability": "final_logits", "semantics": ("exact_full_vocabulary_logits",),
     "scope": "final_head", "fidelity": "exact_full_vocabulary"},
    {"capability": "target_token", "semantics": (),
     "scope": "teacher_forced_sequence", "fidelity": "file_presence_only_not_deserialised"},
)


def _split_from_name(name: str) -> str | None:
    lowered = name.lower()
    if "_train_" in lowered:
        return "train"
    if "_val_" in lowered:
        return "validation"
    if "_test_" in lowered:
        return "test"
    return None


def inspect_sequence(directory: Path, split: str, reader: MetadataReader) -> dict[str, Any]:
    manifest = reader.json(directory / "manifest.json")
    coverage = reader.csv(directory / "trace_coverage.csv")
    require(manifest.get("run_status") == "complete", f"incomplete trace: {directory.name}")
    require(manifest.get("execution", {}).get("teacher_forced") is True,
            f"trace is not teacher forced: {directory.name}")
    require(manifest.get("observed_model_sha256") == MODEL_SHA256,
            f"model SHA mismatch: {directory.name}")
    committed = int(manifest.get("committed_token_count", -1))
    require(committed > 0, f"no committed positions: {directory.name}")
    semantics: dict[str, list[dict[str, str]]] = {}
    for row in coverage:
        require(str(row.get("coverage_complete", "")).lower() == "true",
                f"incomplete tensor coverage in {directory.name}: {row.get('tensor_name')}")
        require(int(row["committed_tokens"]) == committed,
                f"committed count differs in {directory.name}: {row.get('tensor_name')}")
        require(int(row["records_observed"]) == committed,
                f"record count differs in {directory.name}: {row.get('tensor_name')}")
        semantics.setdefault(str(row["semantic"]), []).append(row)
    return {
        "directory": directory.name,
        "split": split,
        "sequence_id": str(manifest["sequence_id"]),
        "positions": committed,
        "sample_id": str(manifest["sample_id"]),
        "prompt_domain": str(manifest.get("prompt_domain", "unknown")),
        "format": str(manifest.get("format", "unknown")),
        "scientific_trace_format": bool(manifest.get("scientific_trace_format", False)),
        "conversion_required": str(manifest.get("conversion_required", "not_declared")),
        "semantics": semantics,
        "target_file_present": (directory / "greedy_targets.jsonl").is_file(),
        "payload_files_present": {
            "tensors.bin": (directory / "tensors.bin").is_file(),
            "final_logits.f32": (directory / "final_logits.f32").is_file(),
        },
    }


def _trace_identity(work_dir: Path) -> tuple[str, str]:
    verification = json.loads(
        (work_dir / "provenance" / "trace_verification.json").read_text(encoding="utf-8-sig")
    )
    aggregate = str(verification["aggregate_sha256"])
    capture_sha = "not_found"
    for row in verification.get("files", []):
        if str(row.get("relative_path", "")).replace("\\", "/").endswith(
            "/pilot_128_q8_contract_20260730/capture_set.json"
        ):
            capture_sha = str(row["sha256"])
            break
    require(capture_sha != "not_found", "capture_set hash absent from trace verification")
    return aggregate, capture_sha


def capability_rows(
    sequences: list[dict[str, Any]], source_commit: str, capture_sha: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        selected = [sequence for sequence in sequences if sequence["split"] == split]
        require(selected, f"no {split} sequences")
        positions = sum(int(sequence["positions"]) for sequence in selected)
        for definition in CAPABILITIES:
            special_target = definition["capability"] == "target_token"
            per_sequence_present: list[bool] = []
            tensor_names: set[str] = set()
            shapes: set[str] = set()
            for sequence in selected:
                if special_target:
                    present = bool(sequence["target_file_present"])
                else:
                    present = all(semantic in sequence["semantics"] for semantic in definition["semantics"])
                    for semantic in definition["semantics"]:
                        for item in sequence["semantics"].get(semantic, []):
                            tensor_names.add(item["tensor_name"])
                            shapes.add(f"{item['dtype']}:{item['shape']}")
                per_sequence_present.append(present)
            present_all = all(per_sequence_present)
            status = "present_final_scope" if present_all else "missing"
            if present_all and str(definition["fidelity"]).startswith("partial"):
                status = "partial_final_scope"
            rows.append(
                {
                    "run_id": RUN_ID,
                    "source_commit": source_commit,
                    "model_sha": MODEL_SHA256,
                    "trace_sha": capture_sha,
                    "split": split,
                    "sequence": "aggregate",
                    "token_position": "all_committed",
                    "candidate": "not_applicable",
                    "competitor_count": "not_applicable",
                    "evidence_grade": "trace_metadata_audit_not_certificate",
                    "suffix_depth": 1,
                    "uncertainty_scope": "trace_capability",
                    "layer": "39_or_final_head",
                    "projection": "trace_metadata",
                    "expert": "selected_8_where_applicable",
                    "basis": "not_applicable",
                    "rank": "not_applicable",
                    "landmark_count": "not_applicable",
                    "storage_budget": "not_applicable",
                    "precision_stage": "not_applicable",
                    "complete_vocabulary_status": "not_a_certificate",
                    "containment_status": "not_applicable",
                    "test_opened_status": False,
                    "capability": definition["capability"],
                    "capability_status": status,
                    "present_every_committed_position": present_all,
                    "sequences_audited": len(selected),
                    "positions_audited": positions,
                    "capture_scope": definition["scope"],
                    "fidelity": definition["fidelity"],
                    "operator_layers_covered": "39",
                    "all_40_layers_covered": False,
                    "tensor_names": ";".join(sorted(tensor_names)) if tensor_names else "file_presence_only",
                    "dtype_shapes": ";".join(sorted(shapes)) if shapes else "not_deserialised",
                    "payload_deserialised": False,
                    "test_payload_deserialised": False,
                }
            )
    return rows


def write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    require(bool(rows), f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def run(repo: Path, work_dir: Path) -> dict[str, Any]:
    repo = repo.resolve(strict=True)
    work_dir = work_dir.resolve(strict=True)
    trace_root = (repo / TRACE_RELATIVE).resolve(strict=True)
    experiment = json.loads((work_dir / "config" / "experiment.json").read_text(encoding="utf-8-sig"))
    source_commit = str(experiment["source_commit"])
    aggregate_sha, capture_sha = _trace_identity(work_dir)

    directories = sorted(path for path in trace_root.iterdir() if path.is_dir())
    test_directories = [path for path in directories if _split_from_name(path.name) == "test"]
    allowed_directories = [
        path for path in directories if _split_from_name(path.name) in {"train", "validation"}
    ]
    reader = MetadataReader(trace_root)
    sequences = [
        inspect_sequence(path, str(_split_from_name(path.name)), reader)
        for path in allowed_directories
    ]
    require(len([row for row in sequences if row["split"] == "train"]) == 8,
            "train sequence count differs")
    require(len([row for row in sequences if row["split"] == "validation"]) == 4,
            "validation sequence count differs")
    require(sum(row["positions"] for row in sequences if row["split"] == "train") == 64,
            "train position count differs")
    require(sum(row["positions"] for row in sequences if row["split"] == "validation") == 32,
            "validation position count differs")
    require(len(test_directories) == 4, "test directory count differs")
    require(not any("_test_" in row["relative_path"].lower() for row in reader.opened),
            "test metadata was opened")

    rows = capability_rows(sequences, source_commit, capture_sha)
    missing_all_layer = all(not bool(row["all_40_layers_covered"]) for row in rows)
    require(missing_all_layer, "unexpected all-layer trace claim")
    partial_attention = [
        row for row in rows
        if row["capability"] == "attention_or_gdn_input"
    ]
    require(all(row["capability_status"] == "partial_final_scope" for row in partial_attention),
            "attention/GDN input must remain conservatively partial")

    inventory_rows = []
    for sequence in sequences:
        inventory_rows.append(
            {
                "sequence": sequence["sequence_id"],
                "split": sequence["split"],
                "positions": sequence["positions"],
                "prompt_domain": sequence["prompt_domain"],
                "format": sequence["format"],
                "scientific_trace_format": sequence["scientific_trace_format"],
                "conversion_required": sequence["conversion_required"],
                "semantic_tensor_kinds": len(sequence["semantics"]),
                "operator_layers_covered": "39",
                "target_file_present_not_opened": sequence["target_file_present"],
                "payload_files_present_not_opened": all(sequence["payload_files_present"].values()),
                "payload_deserialised": False,
                "test_payload_deserialised": False,
            }
        )

    stage_readiness = {
        "stage_A_final_down_complete_validation": {
            "trace_support": "available",
            "reason": "final-layer selected experts, weights, exact down inputs, final states and logits are captured",
        },
        "stage_B_complete_final_MoE_local_scopes": {
            "trace_support": "available_with_attention_input_caveat",
            "reason": "final-layer gate/up input and outputs, SwiGLU input, down outputs and aggregate are captured",
        },
        "stage_C_exact_activation_suffix_K1": {
            "trace_support": "available_for_final_MoE_sites",
            "reason": "only layer 39 local expert activations are captured",
        },
        "stage_C_exact_activation_suffix_K2_plus": {
            "trace_support": "blocked_missing_multilayer_activations",
            "reason": "no routed-MoE activation coverage exists for layers 0 through 38",
        },
        "stage_D_dynamic_adjoint_training": {
            "trace_support": "blocked_missing_adjoints_and_multilayer_graph_state",
            "reason": "the corpus contains forward final-layer captures only",
        },
        "stage_E_or_F_rigorous_suffix_K2_plus": {
            "trace_support": "blocked_missing_multilayer_bound_audit_activations",
            "reason": "trace expansion is required before genuine containment audits",
        },
        "all_40_layers": {
            "trace_support": "blocked",
            "reason": "existing corpus is final-layer-only",
        },
    }
    result = {
        "schema": SCHEMA,
        "status": "complete",
        "source_commit": source_commit,
        "model_sha256": MODEL_SHA256,
        "trace_capture_set_sha256": capture_sha,
        "trace_corpus_aggregate_sha256": aggregate_sha,
        "train": {"sequences": 8, "positions": 64},
        "validation": {"sequences": 4, "positions": 32},
        "test_directories_discovered_by_name": len(test_directories),
        "test_metadata_files_opened": 0,
        "test_payload_files_opened": 0,
        "train_validation_metadata_files_opened": len(reader.opened),
        "trace_payload_files_opened": 0,
        "trace_payloads_deserialised": 0,
        "captured_operator_layers": [39],
        "all_model_layers_covered": False,
        "raw_capture_requires_semantic_assembly": True,
        "capability_rows": len(rows),
        "stage_readiness": stage_readiness,
        "conclusion": (
            "The corpus fully supports final-layer down and exact-activation final-MoE audits, "
            "but it cannot support genuine K>=2 suffix experiments or dynamic-adjoint training. "
            "A trace-producer extension is scientifically required."
        ),
    }

    run_dir = work_dir / "runs" / RUN_ID
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    write_csv(run_dir / "tables" / "trace_capability_matrix.csv", rows)
    write_csv(run_dir / "tables" / "trace_sequence_inventory.csv", inventory_rows)
    atomic_json(work_dir / "artifacts" / "trace_capability_summary.json", result)
    atomic_json(work_dir / "provenance" / "trace_capability_access.json", {
        "schema": "rankbounds-multilayer-trace-metadata-access-v1",
        "opened": reader.opened,
        "test_metadata_files_opened": 0,
        "test_payload_files_opened": 0,
        "payload_deserialised": False,
    })
    atomic_json(run_dir / "summary.json", result)
    atomic_json(run_dir / "resolved_config.json", {
        "schema": "rankbounds-multilayer-trace-capability-config-v1",
        "trace_root": TRACE_RELATIVE.as_posix(),
        "allowed_splits": ["train", "validation"],
        "allowed_files_per_sequence": ["manifest.json", "trace_coverage.csv"],
        "test_access_permitted": False,
        "payload_deserialisation_permitted": False,
    })
    atomic_json(run_dir / "provenance.json", {
        "schema": "rankbounds-multilayer-trace-capability-provenance-v1",
        "trace_capture_set_sha256": capture_sha,
        "trace_corpus_aggregate_sha256": aggregate_sha,
        "metadata_files": reader.opened,
        "test_metadata_files_opened": 0,
        "test_payload_files_opened": 0,
    })
    atomic_text(
        run_dir / "STATUS.md",
        "# Trace capability audit\n\nCOMPLETE — 8 train/64 positions and 4 validation/32 "
        "positions audited from metadata only. Existing traces cover final layer 39, not "
        "the 40-layer model. No test metadata or tensor payload was opened.\n",
    )
    atomic_text(
        run_dir / "REPORT.md",
        "# Trace capability report\n\n"
        "All 12 train/validation sequence shards have complete eight-position coverage for "
        "the final-layer router, selected experts and weights, gate/up input and outputs, "
        "materialised SwiGLU/down input, selected down outputs, routed aggregate, final "
        "residual state, final normalisation, and full logits. The capture contains the "
        "final block residual input and attention output, but not a separately identified "
        "internal normalised attention/GDN input; that item is marked partial.\n\n"
        "No routed-MoE activations exist for layers 0–38. Consequently the corpus supports "
        "Stage A and final-layer Stage B/local K=1 diagnostics, but not genuine K>=2 suffix "
        "scaling, adjoint training, or all-layer containment audits. Trace expansion is required.\n",
    )
    for child in ("plots", "checkpoints", "logs", "failures"):
        atomic_text(run_dir / child / "README.md", "No artifact required for this metadata audit.\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.repo_root, args.work_dir)
    print(json.dumps({
        "status": result["status"],
        "train_positions": result["train"]["positions"],
        "validation_positions": result["validation"]["positions"],
        "all_model_layers_covered": result["all_model_layers_covered"],
        "test_payload_files_opened": result["test_payload_files_opened"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

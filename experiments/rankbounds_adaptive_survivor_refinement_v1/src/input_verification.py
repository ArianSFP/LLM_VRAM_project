"""Bind this experiment to independently parsed GGUF geometry and hashes.

The GGUF index report is produced by the authenticated read-only parser from
the trace experiment.  The exhaustive repository-outside manifest supplies
the model payload digest, avoiding a second 36.9 GB read while retaining an
independent geometry parse and direct content binding.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import numpy as np


SOURCE_BRANCH = "agent/rankbounds-candidate-major-direct-pair-v1"
SOURCE_COMMIT = "2258680e8fe888429012ff5741b54bef45ef2144"
MODEL_RELATIVE = "Qwen3.6-35B-A3B-Q8_0.gguf"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
MODEL_BYTES = 36_903_140_320
G_RELATIVE = "experiments/rankbounds_folded_mips_certificate_v1/databases/genuine_factor_validation/G_folded.f64"
G_SHA256 = "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e"
SPLIT_RELATIVE = "experiments/rankbounds_token_certification_v1/corpus/split_manifest.json"
SPLIT_SHA256 = "2a07fc44998ee2ccf967512374aef98d424c822cdc573089c713f681b0e39f9f"
CAPTURE_RELATIVE = "experiments/rankbounds_token_certification_v1/traces/pilot_128_q8_contract_20260730/capture_set.json"
CAPTURE_SHA256 = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_row(manifest: dict[str, Any], relative: str) -> dict[str, Any]:
    rows = [row for row in manifest.get("files", []) if row.get("relative_path") == relative]
    if len(rows) != 1:
        raise RuntimeError(f"manifest selector returned {len(rows)} rows: {relative}")
    return dict(rows[0])


def tensor_row(inventory: Path, name: str) -> dict[str, str]:
    with inventory.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("tensor_name") == name]
    if len(rows) != 1:
        raise RuntimeError(f"tensor selector returned {len(rows)} rows: {name}")
    return rows[0]


def code_tree(work_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for root_name in ("src", "scripts", "tests"):
        root = work_dir / root_name
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().casefold()):
            if path.is_file() and path.suffix.casefold() in {".py", ".ps1"}:
                rows.append(
                    {
                        "path": path.relative_to(work_dir).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                )
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "algorithm": "sha256",
        "file_count": len(rows),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def run(work_dir: Path) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    repo = work_dir.parents[1]
    provenance = work_dir / "provenance"
    outside = read_json(provenance / "repository_outside_before.json")
    checkpoint = read_json(provenance / "source_checkpoint_before.json")
    geometry = read_json(provenance / "model_verification_geometry.json")
    split = read_json(work_dir / "config/split_manifest.json")
    access = read_json(work_dir / "config/test_access.json")
    ledger = read_json(provenance / "test_access_ledger.json")

    model = manifest_row(outside, MODEL_RELATIVE)
    folded_g = manifest_row(outside, G_RELATIVE)
    source_split = manifest_row(outside, SPLIT_RELATIVE)
    capture = manifest_row(outside, CAPTURE_RELATIVE)
    output = tensor_row(work_dir / "artifacts/gguf_tensor_inventory.csv", "output.weight")
    output_norm = tensor_row(work_dir / "artifacts/gguf_tensor_inventory.csv", "output_norm.weight")
    observed_geometry = geometry["gguf"]["geometry"]["observed"]
    expected_geometry = {
        "layers": 40,
        "experts": 256,
        "selected_experts": 8,
        "residual_width": 2048,
        "expert_intermediate_width": 512,
    }
    test_closed = (
        split.get("test", {}).get("opened") is False
        and split.get("test", {}).get("payload_reads") == 0
        and access.get("opened") is False
        and access.get("payload_reads") == 0
        and ledger.get("opened") is False
        and ledger.get("payload_reads") == 0
    )
    checks = {
        "source_branch": checkpoint.get("source_branch") == SOURCE_BRANCH,
        "source_commit": checkpoint.get("source_commit") == SOURCE_COMMIT,
        "model_sha256": model.get("sha256") == MODEL_SHA256,
        "model_bytes": int(model.get("bytes", -1)) == MODEL_BYTES,
        "gguf_version": geometry.get("gguf", {}).get("version") == 3,
        "gguf_tensor_count": geometry.get("gguf", {}).get("tensor_count") == 733,
        "gguf_geometry": observed_geometry == expected_geometry,
        "routed_tensor_count": geometry["gguf"]["geometry"].get("routed_tensor_count") == 120,
        "final_down_shape": geometry["gguf"]["geometry"]["logical_projection_shapes"].get("down") == [2048, 512],
        "output_matrix_shape": output.get("ggml_dimensions") == "2048x248320",
        "output_norm_shape": output_norm.get("ggml_dimensions") == "2048",
        "folded_g_sha256": folded_g.get("sha256") == G_SHA256,
        "folded_g_shape_bytes": int(folded_g.get("bytes", -1)) == 248_320 * 2_048 * 8,
        "split_manifest_sha256": source_split.get("sha256") == SPLIT_SHA256,
        "capture_set_sha256": capture.get("sha256") == CAPTURE_SHA256,
        "test_closed": test_closed,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"input verification failed: {failed}")

    now = datetime.now(timezone.utc).isoformat()
    model_payload = {
        "schema": "rankbounds-adaptive-survivor-model-verification-v1",
        "verified_utc": now,
        "status": "verified",
        "path": str((repo / MODEL_RELATIVE).resolve()),
        "sha256_expected": MODEL_SHA256,
        "sha256_observed": model["sha256"],
        "sha256_verified": True,
        "sha256_origin": "repository_outside_before.json direct content hash",
        "bytes": model["bytes"],
        "gguf_version": geometry["gguf"]["version"],
        "tensor_count": geometry["gguf"]["tensor_count"],
        "geometry": observed_geometry,
        "final_down_logical_shape": [2048, 512],
        "folded_output_shape": [248320, 2048],
        "geometry_parser_report": "provenance/model_verification_geometry.json",
        "checks": checks,
    }
    write_json(provenance / "model_verification.json", model_payload)
    write_json(
        provenance / "reused_artifacts.json",
        {
            "schema": "rankbounds-adaptive-survivor-reused-artifacts-v1",
            "generated_utc": now,
            "source_branch": SOURCE_BRANCH,
            "source_commit": SOURCE_COMMIT,
            "artifacts": [
                {"path": MODEL_RELATIVE, "sha256": model["sha256"], "bytes": model["bytes"], "mode": "read_only"},
                {"path": G_RELATIVE, "sha256": folded_g["sha256"], "bytes": folded_g["bytes"], "mode": "read_only_memmap"},
                {"path": SPLIT_RELATIVE, "sha256": source_split["sha256"], "bytes": source_split["bytes"], "mode": "aggregate_metadata_only"},
                {"path": CAPTURE_RELATIVE, "sha256": capture["sha256"], "bytes": capture["bytes"], "mode": "train_validation_allowlist_only"},
            ],
            "test_payload_reads": 0,
        },
    )
    write_json(
        provenance / "environment.json",
        {
            "schema": "rankbounds-adaptive-survivor-environment-v1",
            "generated_utc": now,
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "python_dont_write_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
            "python_pycache_prefix": os.environ.get("PYTHONPYCACHEPREFIX"),
            "temp": os.environ.get("TEMP"),
            "tmp": os.environ.get("TMP"),
            "git_version": subprocess.run(["git", "--version"], check=True, text=True, stdout=subprocess.PIPE).stdout.strip(),
        },
    )
    write_json(
        provenance / "implementation_freeze.json",
        {
            "schema": "rankbounds-adaptive-survivor-implementation-freeze-input-v1",
            "generated_utc": now,
            "status": "ready_for_operating_point_freeze",
            "source_commit": SOURCE_COMMIT,
            "code_tree": code_tree(work_dir),
            "test_opened": False,
            "test_payload_reads": 0,
            "note": "config/frozen_operating_point.json is the authoritative operating-point freeze.",
        },
    )
    result = {
        "schema": "rankbounds-adaptive-survivor-input-verification-v1",
        "status": "verified",
        "checks": checks,
        "model_sha256": MODEL_SHA256,
        "test_payload_reads": 0,
    }
    write_json(provenance / "input_verification.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.work_dir), sort_keys=True))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

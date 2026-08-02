"""Bind independently parsed GGUF geometry to content-hashed inputs."""

from __future__ import annotations

import argparse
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


MODEL_RELATIVE = "Qwen3.6-35B-A3B-Q8_0.gguf"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
G_RELATIVE = "experiments/rankbounds_folded_mips_certificate_v1/databases/genuine_factor_validation/G_folded.f64"
G_SHA = "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e"
SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
SPLIT_RELATIVE = "experiments/rankbounds_token_certification_v1/corpus/split_manifest.json"
SPLIT_SHA = "2a07fc44998ee2ccf967512374aef98d424c822cdc573089c713f681b0e39f9f"
CAPTURE_RELATIVE = "experiments/rankbounds_token_certification_v1/traces/pilot_128_q8_contract_20260730/capture_set.json"
CAPTURE_SHA = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def row_by_path(manifest: dict[str, Any], relative_path: str) -> dict[str, Any]:
    matches = [row for row in manifest["files"] if row["relative_path"] == relative_path]
    if len(matches) != 1:
        raise RuntimeError(f"manifest path selector returned {len(matches)} rows: {relative_path}")
    return matches[0]


def run(work_dir: Path) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    repo = work_dir.parents[1]
    provenance = work_dir / "provenance"
    outside = read_json(provenance / "repository_outside_before.json")
    checkpoint = read_json(provenance / "source_checkpoint_before.json")
    geometry_report = read_json(provenance / "model_verification_geometry.json")
    access = read_json(provenance / "test_access_ledger.json")
    model_row = row_by_path(outside, MODEL_RELATIVE)
    g_row = row_by_path(outside, G_RELATIVE)
    split_row = row_by_path(outside, SPLIT_RELATIVE)
    capture_row = row_by_path(outside, CAPTURE_RELATIVE)
    observed = geometry_report["gguf"]["geometry"]["observed"]
    expected_geometry = {
        "layers": 40,
        "experts": 256,
        "selected_experts": 8,
        "residual_width": 2048,
        "expert_intermediate_width": 512,
    }
    checks = {
        "source_commit": checkpoint["source_commit"] == SOURCE_COMMIT,
        "model_sha256": model_row["sha256"] == MODEL_SHA,
        "model_bytes": int(model_row["bytes"]) == 36_903_140_320,
        "gguf_geometry": observed == expected_geometry,
        "routed_tensor_count": geometry_report["gguf"]["geometry"]["routed_tensor_count"] == 120,
        "final_down_shape": geometry_report["gguf"]["geometry"]["logical_projection_shapes"]["down"] == [2048, 512],
        "folded_g_sha256": g_row["sha256"] == G_SHA,
        "folded_g_bytes": int(g_row["bytes"]) == 248_320 * 2_048 * 8,
        "split_manifest_sha256": split_row["sha256"] == SPLIT_SHA,
        "capture_set_sha256": capture_row["sha256"] == CAPTURE_SHA,
        "test_closed": access == {
            "schema": "rankbounds-candidate-major-test-access-ledger-v1",
            "authorized": False,
            "opened": False,
            "payload_reads": 0,
            "events": [],
        },
    }
    if not all(checks.values()):
        raise RuntimeError(f"input verification failed: {[key for key, value in checks.items() if not value]}")
    model_payload = {
        "schema": "rankbounds-candidate-major-model-verification-v1",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "status": "verified",
        "sha256": model_row["sha256"],
        "sha256_origin": "repository_outside_before.json direct content hash",
        "bytes": model_row["bytes"],
        "gguf_version": geometry_report["gguf"]["version"],
        "tensor_count": geometry_report["gguf"]["tensor_count"],
        "geometry": observed,
        "final_down_logical_shape": [2048, 512],
        "folded_output_shape": [248320, 2048],
        "checks": checks,
    }
    write_json(provenance / "model_verification.json", model_payload)
    reused = {
        "schema": "rankbounds-candidate-major-reused-artifacts-v1",
        "source_commit": SOURCE_COMMIT,
        "artifacts": [
            {"path": MODEL_RELATIVE, "sha256": model_row["sha256"], "bytes": model_row["bytes"], "mode": "read_only"},
            {"path": G_RELATIVE, "sha256": g_row["sha256"], "bytes": g_row["bytes"], "mode": "read_only_memmap"},
            {"path": SPLIT_RELATIVE, "sha256": split_row["sha256"], "bytes": split_row["bytes"], "mode": "baseline_metadata_only"},
            {"path": CAPTURE_RELATIVE, "sha256": capture_row["sha256"], "bytes": capture_row["bytes"], "mode": "train_validation_allowlist_only"},
        ],
        "test_payload_reads": 0,
    }
    write_json(provenance / "reused_artifacts.json", reused)
    environment = {
        "schema": "rankbounds-candidate-major-environment-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "python_dont_write_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        "python_pycache_prefix": os.environ.get("PYTHONPYCACHEPREFIX"),
        "tmp": os.environ.get("TMP"),
        "temp": os.environ.get("TEMP"),
        "git_version": subprocess.run(["git", "--version"], check=True, text=True, stdout=subprocess.PIPE).stdout.strip(),
    }
    write_json(provenance / "environment.json", environment)
    result = {"status": "verified", "checks": checks, "model_sha256": MODEL_SHA}
    write_json(provenance / "input_verification.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.work_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


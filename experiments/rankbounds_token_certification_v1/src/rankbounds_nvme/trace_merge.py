"""Merge independently immutable v2 sequence shards into one manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .trace_v2 import (
    AUTHORITATIVE_MODEL_SHA256,
    QWEN_GEOMETRY,
    TraceDataset,
    TraceWriter,
    sha256_file,
    validate_trace,
)


_RAW_HASH_FIELDS = {
    "raw_capture_manifest_sha256",
    "raw_capture_metadata_sha256",
    "raw_capture_payload_sha256",
}


def _without_raw_hashes(value: Mapping[str, object]) -> dict[str, object]:
    return {key: item for key, item in value.items() if key not in _RAW_HASH_FIELDS}


def merge_trace_manifests(
    manifests: Sequence[str | Path],
    output_directory: str | Path,
) -> Path:
    if len(manifests) < 2:
        raise ValueError("trace merge requires at least two manifests")
    datasets = [
        TraceDataset.open(
            path,
            expected_model_sha256=AUTHORITATIVE_MODEL_SHA256,
            expected_geometry=QWEN_GEOMETRY,
            allow_legacy_v1=False,
        )
        for path in manifests
    ]
    validations = [dataset.validate() for dataset in datasets]
    first = datasets[0].manifest
    first_backend = _without_raw_hashes(first.backend)
    for dataset in datasets[1:]:
        candidate = dataset.manifest
        if candidate.capture_mode != first.capture_mode:
            raise ValueError("cannot merge different capture modes")
        if candidate.model_path != first.model_path:
            raise ValueError("cannot merge different model paths")
        if dict(candidate.geometry) != dict(first.geometry):
            raise ValueError("cannot merge different model geometries")
        if dict(candidate.semantics) != dict(first.semantics):
            raise ValueError("cannot merge different trace semantics")
        if _without_raw_hashes(candidate.backend) != first_backend:
            raise ValueError("cannot merge different backend contracts")

    output = Path(output_directory).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"immutable merged output is not empty: {output}")
    backend: dict[str, Any] = dict(first_backend)
    backend["source_trace_manifests"] = [
        {
            "path": str(dataset.manifest.path),
            "sha256": sha256_file(dataset.manifest.path),
            "raw_capture_manifest_sha256": dataset.manifest.backend.get(
                "raw_capture_manifest_sha256"
            ),
            "raw_capture_metadata_sha256": dataset.manifest.backend.get(
                "raw_capture_metadata_sha256"
            ),
            "raw_capture_payload_sha256": dataset.manifest.backend.get(
                "raw_capture_payload_sha256"
            ),
        }
        for dataset in datasets
    ]
    writer = TraceWriter(
        output / "manifest.json",
        capture_mode=first.capture_mode,
        model_sha256=first.model_sha256,
        model_path=first.model_path,
        geometry=first.geometry,
        backend=backend,
        semantics=first.semantics,
    )
    seen_sequences: set[str] = set()
    for dataset in datasets:
        for shard_number, arrays in enumerate(dataset.iter_shards()):
            sequences = {str(value) for value in arrays["sequence_id"].tolist()}
            overlap = seen_sequences & sequences
            if overlap:
                raise ValueError(
                    "a whole sequence appears in more than one input: "
                    + ", ".join(sorted(overlap))
                )
            seen_sequences.update(sequences)
            label = "_".join(sorted(sequences))
            writer.add_shard(f"{label}_{shard_number:03d}.npz", arrays)
    result = writer.finalize()
    validate_trace(
        result,
        expected_model_sha256=AUTHORITATIVE_MODEL_SHA256,
        expected_geometry=QWEN_GEOMETRY,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result = merge_trace_manifests(args.manifest, args.output)
    validation = validate_trace(
        result,
        expected_model_sha256=AUTHORITATIVE_MODEL_SHA256,
        expected_geometry=QWEN_GEOMETRY,
    )
    print(
        json.dumps(
            {
                "manifest": str(result),
                "status": "pass",
                "sequences": validation.sequences,
                "committed_tokens": validation.committed_tokens,
                "records": validation.records,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

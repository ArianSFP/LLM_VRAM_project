from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dual_database import DualRowIdentity, DualRowProvenance, write_dual_row
from dual_reference import IntervalVector
from nvme_io_study import (
    BenchmarkRequest,
    MODEL_SHA256,
    PAGE_BYTES,
    _canonical_json,
    benchmark_record,
    load_validation_pairs,
    validate_dual_blob,
    validate_resume_without_mutation,
    validate_scalar_blob,
)


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _write_dual(path: Path) -> None:
    write_dual_row(
        path,
        DualRowIdentity("D", 7, None, 10, 20),
        DualRowProvenance(
            model_sha256=MODEL_SHA256,
            trace_sha256=_digest("trace"),
            source_tensor_sha256=_digest("source"),
            construction_method="test",
            arithmetic_bound="outward",
        ),
        IntervalVector(
            np.linspace(-1.0, 1.0, 512),
            np.full(512, 2.0**-50),
            "test",
        ),
        extra={"test": True},
    )


def _write_scalar(path: Path, *, source_checksum: str) -> None:
    payload = np.arange(8, dtype="<f8").tobytes()
    core = {
        "magic": "RANKBOUNDS_SCALAR_LOOKUP_V1",
        "model_id": "codebook-test",
        "codebook_sha256": _digest("codebook"),
        "source_dual_checksum": source_checksum,
        "block_size": 8,
        "dimension": 8,
        "stages": [
            {
                "stage": 0,
                "kind": "center",
                "shape": [1, 8],
                "offset": PAGE_BYTES,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ],
        "total_bytes": 2 * PAGE_BYTES,
        "alignment_bytes": PAGE_BYTES,
    }
    header = {
        **core,
        "record_checksum_sha256": hashlib.sha256(
            _canonical_json(core) + payload
        ).hexdigest(),
    }
    encoded = _canonical_json(header) + b"\n"
    blob = (
        encoded
        + b"\0" * (PAGE_BYTES - len(encoded))
        + payload
        + b"\0" * (PAGE_BYTES - len(payload))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)


def test_dual_benchmark_counts_application_bytes_and_resume(tmp_path: Path) -> None:
    path = tmp_path / "row.dual"
    _write_dual(path)
    validated = validate_dual_blob(path.read_bytes())
    assert validated.logical_payload_bytes == 8192
    request = BenchmarkRequest(
        path=path,
        record_kind="dual",
        split="validation",
        sequence="val",
        token_position=1,
        route_signature=_digest("route"),
        candidate=10,
        competitor=20,
        expert=7,
        trace_sha=_digest("trace-payload"),
        representation="test_dual",
        precision_stage="exact",
        block_size=16,
        codebook="not_applicable",
    )
    result = benchmark_record(request, run_id="test")
    assert result["first_read_call_bytes"] == 3 * PAGE_BYTES
    assert result["immediate_warm_read_call_bytes"] == 3 * PAGE_BYTES
    assert result["logical_4k_pages_touched"] == 3
    assert result["observed_physical_device_bytes"] == ""
    resume = validate_resume_without_mutation(path)
    assert resume["created"] is False
    assert resume["sha256_unchanged"] is True


def test_scalar_linkage_is_authenticated_and_corruption_fails(
    tmp_path: Path,
) -> None:
    dual_path = tmp_path / "row.dual"
    _write_dual(dual_path)
    dual_checksum = validate_dual_blob(dual_path.read_bytes()).record_checksum
    scalar_path = tmp_path / "row.scalar"
    _write_scalar(scalar_path, source_checksum=dual_checksum)
    validated = validate_scalar_blob(scalar_path.read_bytes())
    assert validated.logical_payload_bytes == 64
    request = BenchmarkRequest(
        path=scalar_path,
        record_kind="scalar",
        split="validation",
        sequence="val",
        token_position=1,
        route_signature=_digest("route"),
        candidate=10,
        competitor=20,
        expert=7,
        trace_sha=_digest("trace-payload"),
        representation="test_scalar",
        precision_stage="all",
        block_size=8,
        codebook="codebook-test",
        linked_dual_path=dual_path,
    )
    result = benchmark_record(request, run_id="test")
    assert result["linked_source_dual_status"].startswith("pass_")
    corrupted = bytearray(scalar_path.read_bytes())
    corrupted[PAGE_BYTES + 1] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        validate_scalar_blob(bytes(corrupted))


def test_validation_selection_rejects_any_nonvalidation_rows(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rows.csv"
    fields = [
        "split",
        "sequence",
        "token_position",
        "precision_stage",
        "codebook",
        "competitor_rank",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "split": "validation",
                "sequence": "val",
                "token_position": 0,
                "precision_stage": 1,
                "codebook": "a",
                "competitor_rank": 1,
            }
        )
        writer.writerow(
            {
                "split": "test",
                "sequence": "closed",
                "token_position": 0,
                "precision_stage": 1,
                "codebook": "a",
                "competitor_rank": 1,
            }
        )
    with pytest.raises(ValueError, match="non-validation"):
        load_validation_pairs(path, token_limit=1)


def test_validation_selection_is_sequence_balanced(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"
    fields = [
        "split",
        "sequence",
        "token_position",
        "precision_stage",
        "codebook",
        "competitor_rank",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for sequence in ("val_a", "val_b"):
            for position in (0, 1):
                for rank in (1, 2):
                    writer.writerow(
                        {
                            "split": "validation",
                            "sequence": sequence,
                            "token_position": position,
                            "precision_stage": 1,
                            "codebook": "a",
                            "competitor_rank": rank,
                        }
                    )
    selected = load_validation_pairs(path, token_limit=2)
    assert {
        (row["sequence"], int(row["token_position"])) for row in selected
    } == {("val_a", 0), ("val_b", 0)}
    assert len(selected) == 4


def test_scalar_header_requires_whole_record_checksum(tmp_path: Path) -> None:
    path = tmp_path / "row.scalar"
    _write_scalar(path, source_checksum=_digest("dual"))
    blob = bytearray(path.read_bytes())
    header_end = blob.index(0)
    header = json.loads(bytes(blob[:header_end]).rstrip(b"\n").decode("ascii"))
    header["record_checksum_sha256"] = "0" * 64
    encoded = _canonical_json(header) + b"\n"
    blob[:PAGE_BYTES] = encoded + b"\0" * (PAGE_BYTES - len(encoded))
    with pytest.raises(ValueError, match="record checksum"):
        validate_scalar_blob(bytes(blob))

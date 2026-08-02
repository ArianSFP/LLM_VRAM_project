from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from experiments.rankbounds_k2_signed_directional_v1.scripts import (
    recover_retained_reference as recovery,
)


WORK_DIR = Path(__file__).resolve().parents[1]
GENUINE_CAPTURE = (
    WORK_DIR
    / "traces"
    / "k2_smoke"
    / "replay-inputs-20260802-01"
    / "enabled"
)


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _controlled_stream(
    root: Path, roles: tuple[str, ...] = recovery.RETAINED_ROLES
) -> tuple[dict[str, object], bytes, bytes]:
    root.mkdir()
    payload = bytearray()
    lines = bytearray()
    for index, role in enumerate(roles):
        value = bytes((index + 1, index + 17))
        offset = len(payload)
        payload.extend(value)
        record = {
            "semantic_role": role,
            "byte_count": len(value),
            "payload_file": "tensors.bin",
            "payload_offset": offset,
            "payload_length": len(value),
            "payload_sha256": _sha(value),
        }
        lines.extend(
            json.dumps(record, separators=(",", ":"), ensure_ascii=True).encode("ascii")
            + b"\n"
        )
    index_bytes = bytes(lines)
    payload_bytes = bytes(payload)
    (root / "tensors.jsonl").write_bytes(index_bytes)
    (root / "tensors.bin").write_bytes(payload_bytes)
    manifest: dict[str, object] = {
        "raw_files": [
            {
                "path": "tensors.jsonl",
                "bytes": len(index_bytes),
                "sha256": _sha(index_bytes),
            },
            {
                "path": "tensors.bin",
                "bytes": len(payload_bytes),
                "sha256": _sha(payload_bytes),
            },
        ]
    }
    return manifest, index_bytes, payload_bytes


def test_genuine_recovery_candidates_reproduce_manifest_hashes() -> None:
    if not GENUINE_CAPTURE.is_dir():
        pytest.skip("genuine smoke capture is not present in this checkout")
    manifest = json.loads((GENUINE_CAPTURE / "manifest.json").read_text(encoding="utf-8"))
    index, payload, records = recovery._candidate_files(GENUINE_CAPTURE, manifest)
    declarations = {item["path"]: item for item in manifest["raw_files"]}
    assert len(records) == len(recovery.RETAINED_ROLES)
    assert len(index) == declarations["retained_reference/tensors.jsonl"]["bytes"]
    assert _sha(index) == declarations["retained_reference/tensors.jsonl"]["sha256"]
    assert len(payload) == declarations["retained_reference/tensors.bin"]["bytes"]
    assert _sha(payload) == declarations["retained_reference/tensors.bin"]["sha256"]


def test_wrong_external_manifest_anchor_fails_before_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    if not GENUINE_CAPTURE.is_dir():
        pytest.skip("genuine smoke capture is not present in this checkout")
    monkeypatch.setattr(recovery, "EXPECTED_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(recovery.RecoveryError, match="external recovery trust anchor"):
        recovery.recover(GENUINE_CAPTURE)


def test_wrong_pinned_writer_anchor_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    if not GENUINE_CAPTURE.is_dir():
        pytest.skip("genuine smoke capture is not present in this checkout")
    monkeypatch.setattr(recovery, "EXPECTED_WRITER_SHA256", "0" * 64)
    with pytest.raises(recovery.RecoveryError, match="writer source SHA-256"):
        recovery.recover(GENUINE_CAPTURE)


def test_altered_source_and_missing_or_duplicate_roles_fail_closed(tmp_path: Path) -> None:
    altered = tmp_path / "altered"
    manifest, _, _ = _controlled_stream(altered)
    (altered / "tensors.bin").write_bytes(b"changed")
    with pytest.raises(recovery.RecoveryError, match="source byte count differs"):
        recovery._candidate_files(altered, manifest)

    missing = tmp_path / "missing"
    manifest, _, _ = _controlled_stream(missing, recovery.RETAINED_ROLES[:-1])
    with pytest.raises(recovery.RecoveryError, match="exact retained-role set"):
        recovery._candidate_files(missing, manifest)

    duplicate = tmp_path / "duplicate"
    roles = recovery.RETAINED_ROLES + (recovery.RETAINED_ROLES[0],)
    manifest, _, _ = _controlled_stream(duplicate, roles)
    with pytest.raises(recovery.RecoveryError, match="duplicate retained semantic role"):
        recovery._candidate_files(duplicate, manifest)


def test_exact_commit_never_overwrites_and_json_equivalence_is_read_only(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    target = root / "artifact.bin"
    recovery._commit_exact(target, b"exact", root=root, label="test artifact")
    recovery._commit_exact(target, b"exact", root=root, label="test artifact")
    with pytest.raises(recovery.RecoveryError, match="existing recovery target differs"):
        recovery._commit_exact(target, b"different", root=root, label="test artifact")
    assert target.read_bytes() == b"exact"

    report = root / "report.json"
    report.write_bytes(b'{\r\n  "status": "pass"\r\n}\r\n')
    recovery._commit_exact(
        report,
        b'{\n  "status": "pass"\n}\n',
        root=root,
        label="test report",
        allow_existing_json_equivalence=True,
    )
    assert b"\r\n" in report.read_bytes()


def test_write_targets_cannot_escape_nest_or_traverse_reparse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(recovery.RecoveryError, match="must be below"):
        recovery._require_safe_file_target(
            tmp_path / "outside.json", root=root, label="report"
        )
    nested = root / "nested"
    nested.mkdir()
    with pytest.raises(recovery.RecoveryError, match="immediate child"):
        recovery._require_safe_file_target(
            nested / "report.json", root=root, label="report"
        )

    reparse = root / "reparse"
    reparse.mkdir()
    original = recovery._is_link_or_reparse

    def marked(path: Path) -> bool:
        return Path(path) == reparse or original(path)

    monkeypatch.setattr(recovery, "_is_link_or_reparse", marked)
    with pytest.raises(recovery.RecoveryError, match="link/reparse point"):
        recovery._require_existing_no_reparse_descendant(
            reparse, root=root, label="candidate", directory=True
        )


def test_report_target_is_constrained_to_workdir_provenance() -> None:
    provenance = WORK_DIR / "provenance"
    safe = recovery._require_safe_file_target(
        provenance / "new-recovery-report.json",
        root=provenance,
        label="recovery provenance report",
    )
    assert safe.parent == provenance
    with pytest.raises(recovery.RecoveryError, match="must be below"):
        recovery._require_safe_file_target(
            GENUINE_CAPTURE / "manifest.json",
            root=provenance,
            label="recovery provenance report",
        )

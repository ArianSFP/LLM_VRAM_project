"""Recover an omitted retained-reference mirror from authenticated callback bytes.

The retained-output writer uses the same ``bounded_writer`` capture serializer as
the callback stream.  For the six retained semantic roles, the payload bytes and
JSON tensor records therefore differ only in their stream-relative payload
offsets.  This tool reconstructs the omitted transfer artifact without inventing
scientific values and commits nothing unless both reconstructed files reproduce
the SHA-256 and byte counts already frozen in the capture manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Sequence


EXPECTED_MANIFEST_SHA256 = (
    "915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee"
)
EXPECTED_LLAMA_CPP_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
EXPECTED_WRITER_SHA256 = (
    "3ef7567467be4ae29ac890208cdca2c4c2694c5de3ffdb9280a6ca8c51ca3ef0"
)
RETAINED_ROLES = (
    "layer38_recurrent_state_before",
    "layer38_recurrent_state_after",
    "layer38_routed_aggregate",
    "layer39_routed_aggregate",
    "final_hidden_state",
    "final_logits",
)
_OFFSET_PATTERN = re.compile(rb'("payload_offset":)([0-9]+)')


class RecoveryError(RuntimeError):
    """Raised when recovery cannot reproduce the authenticated artifact."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RecoveryError(message)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _lexical_absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _lexically_below(path: Path, root: Path) -> bool:
    try:
        common = os.path.commonpath((os.fspath(path), os.fspath(root)))
    except ValueError:
        return False
    return os.path.normcase(common) == os.path.normcase(os.fspath(root)) and path != root


def _is_link_or_reparse(path: Path) -> bool:
    try:
        metadata = path.lstat()
    except OSError as error:
        raise RecoveryError(f"cannot inspect path metadata: {path}: {error}") from error
    if stat.S_ISLNK(metadata.st_mode):
        return True
    flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(flag and getattr(metadata, "st_file_attributes", 0) & flag)


def _require_existing_no_reparse_descendant(
    path: Path, *, root: Path, label: str, directory: bool
) -> Path:
    lexical_root = _lexical_absolute(root)
    lexical_path = _lexical_absolute(path)
    _require(_lexically_below(lexical_path, lexical_root), f"{label} must be below {lexical_root}")
    _require(lexical_root.is_dir(), f"allowed root is unavailable: {lexical_root}")
    _require(not _is_link_or_reparse(lexical_root), f"allowed root is a reparse point: {lexical_root}")
    cursor = lexical_root
    for component in lexical_path.relative_to(lexical_root).parts:
        cursor = cursor / component
        _require(os.path.lexists(cursor), f"{label} is unavailable: {cursor}")
        _require(not _is_link_or_reparse(cursor), f"{label} traverses a link/reparse point: {cursor}")
    resolved = lexical_path.resolve(strict=True)
    resolved_root = lexical_root.resolve(strict=True)
    _require(_lexically_below(resolved, resolved_root), f"{label} resolves outside {resolved_root}")
    _require(
        resolved.is_dir() if directory else resolved.is_file(),
        f"{label} is not a {'directory' if directory else 'file'}: {resolved}",
    )
    return resolved


def _require_safe_file_target(path: Path, *, root: Path, label: str) -> Path:
    lexical_root = _lexical_absolute(root)
    lexical_path = _lexical_absolute(path)
    _require(_lexically_below(lexical_path, lexical_root), f"{label} must be below {lexical_root}")
    _require(
        lexical_path.parent == lexical_root,
        f"{label} must be an immediate child of {lexical_root}",
    )
    _require(not _is_link_or_reparse(lexical_root), f"{label} root is a reparse point")
    if os.path.lexists(lexical_path):
        _require(not _is_link_or_reparse(lexical_path), f"{label} is a link/reparse point")
        _require(lexical_path.is_file(), f"{label} exists but is not a file")
    return lexical_path


def _declared_raw_file(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    entries = manifest.get("raw_files")
    _require(isinstance(entries, list), "manifest.raw_files must be an array")
    matches = [item for item in entries if isinstance(item, dict) and item.get("path") == name]
    _require(len(matches) == 1, f"manifest must declare exactly one {name}")
    item = matches[0]
    _require(isinstance(item.get("bytes"), int) and item["bytes"] >= 0, f"invalid byte count for {name}")
    sha256 = item.get("sha256")
    _require(
        isinstance(sha256, str)
        and len(sha256) == 64
        and all(character in "0123456789abcdef" for character in sha256),
        f"invalid SHA-256 for {name}",
    )
    return item


def _validate_source_file(root: Path, manifest: dict[str, Any], name: str) -> Path:
    declaration = _declared_raw_file(manifest, name)
    path = _require_existing_no_reparse_descendant(
        root / name, root=root, label=f"authenticated source file {name}", directory=False
    )
    _require(path.stat().st_size == declaration["bytes"], f"source byte count differs: {name}")
    _require(_sha256_file(path) == declaration["sha256"], f"source SHA-256 differs: {name}")
    return path


def _candidate_files(root: Path, manifest: dict[str, Any]) -> tuple[bytes, bytes, list[dict[str, Any]]]:
    index_path = _validate_source_file(root, manifest, "tensors.jsonl")
    payload_path = _validate_source_file(root, manifest, "tensors.bin")

    selected: dict[str, tuple[bytes, dict[str, Any]]] = {}
    for line_number, line in enumerate(index_path.read_bytes().splitlines(keepends=True), start=1):
        _require(line.endswith(b"\n"), f"tensors.jsonl:{line_number} lacks LF termination")
        try:
            record = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RecoveryError(f"invalid tensors.jsonl:{line_number}: {error}") from error
        _require(isinstance(record, dict), f"tensors.jsonl:{line_number} is not an object")
        role = record.get("semantic_role")
        if role not in RETAINED_ROLES:
            continue
        _require(role not in selected, f"duplicate retained semantic role: {role}")
        selected[str(role)] = (line, record)

    _require(set(selected) == set(RETAINED_ROLES), "main callback stream lacks an exact retained-role set")

    candidate_payload = bytearray()
    candidate_index = bytearray()
    recovery_records: list[dict[str, Any]] = []
    with payload_path.open("rb", buffering=0) as payload_stream:
        for role in RETAINED_ROLES:
            source_line, record = selected[role]
            offset = record.get("payload_offset")
            length = record.get("payload_length")
            payload_sha256 = record.get("payload_sha256")
            _require(isinstance(offset, int) and offset >= 0, f"invalid payload offset for {role}")
            _require(isinstance(length, int) and length > 0, f"invalid payload length for {role}")
            _require(record.get("byte_count") == length, f"byte_count differs for {role}")
            _require(isinstance(payload_sha256, str), f"payload SHA-256 missing for {role}")
            payload_stream.seek(offset)
            payload = payload_stream.read(length)
            _require(len(payload) == length, f"payload is truncated for {role}")
            _require(_sha256_bytes(payload) == payload_sha256, f"payload SHA-256 differs for {role}")

            retained_offset = len(candidate_payload)
            candidate_payload.extend(payload)
            matches = list(_OFFSET_PATTERN.finditer(source_line))
            _require(len(matches) == 1, f"payload_offset serialization is ambiguous for {role}")
            match = matches[0]
            serialized_source_offset = int(match.group(2))
            _require(serialized_source_offset == offset, f"serialized payload offset differs for {role}")
            retained_line = (
                source_line[: match.start(2)]
                + str(retained_offset).encode("ascii")
                + source_line[match.end(2) :]
            )
            candidate_index.extend(retained_line)
            recovery_records.append(
                {
                    "semantic_role": role,
                    "source_payload_offset": offset,
                    "retained_payload_offset": retained_offset,
                    "payload_length": length,
                    "payload_sha256": payload_sha256,
                }
            )
    return bytes(candidate_index), bytes(candidate_payload), recovery_records


def _commit_exact(
    path: Path,
    payload: bytes,
    *,
    root: Path,
    label: str,
    allow_existing_json_equivalence: bool = False,
) -> None:
    path = _require_safe_file_target(path, root=root, label=label)
    if os.path.lexists(path):
        _require(path.is_file(), f"recovery target exists but is not a file: {path}")
        observed = path.read_bytes()
        if observed != payload and allow_existing_json_equivalence:
            try:
                equivalent = json.loads(observed) == json.loads(payload)
            except (UnicodeDecodeError, json.JSONDecodeError):
                equivalent = False
            _require(equivalent, f"existing recovery target differs: {path}")
        else:
            _require(observed == payload, f"existing recovery target differs: {path}")
        return
    temporary = path.with_name(path.name + ".recovery.partial")
    _require(not os.path.lexists(temporary), f"stale recovery partial exists: {temporary}")
    with temporary.open("xb", buffering=0) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _require(not _is_link_or_reparse(path), f"committed recovery target became a reparse point: {path}")
    _require(path.read_bytes() == payload, f"committed recovery target differs: {path}")


def recover(capture_directory: Path, report_path: Path | None = None) -> dict[str, Any]:
    work_dir = Path(__file__).resolve(strict=True).parents[1]
    traces_root = _require_existing_no_reparse_descendant(
        work_dir / "traces", root=work_dir, label="WORK_DIR traces root", directory=True
    )
    provenance_root = _require_existing_no_reparse_descendant(
        work_dir / "provenance", root=work_dir, label="WORK_DIR provenance root", directory=True
    )
    root = _require_existing_no_reparse_descendant(
        capture_directory, root=traces_root, label="capture directory", directory=True
    )
    manifest_path = _require_existing_no_reparse_descendant(
        root / "manifest.json", root=root, label="capture manifest", directory=False
    )
    manifest_sha256 = _sha256_file(manifest_path)
    _require(
        manifest_sha256 == EXPECTED_MANIFEST_SHA256,
        "manifest SHA-256 differs from the external recovery trust anchor",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _require(isinstance(manifest, dict), "manifest root is not an object")
    _require(
        manifest.get("llama_cpp_commit") == EXPECTED_LLAMA_CPP_COMMIT,
        "capture llama.cpp commit differs from the pinned writer source",
    )
    writer_path = _require_existing_no_reparse_descendant(
        work_dir / "src" / "llama_ranktrace_k2" / "trace-writer.cpp",
        root=work_dir,
        label="pinned writer source",
        directory=False,
    )
    writer_sha256 = _sha256_file(writer_path)
    _require(writer_sha256 == EXPECTED_WRITER_SHA256, "pinned writer source SHA-256 differs")

    index_declaration = _declared_raw_file(manifest, "retained_reference/tensors.jsonl")
    payload_declaration = _declared_raw_file(manifest, "retained_reference/tensors.bin")
    candidate_index, candidate_payload, records = _candidate_files(root, manifest)

    _require(len(candidate_index) == index_declaration["bytes"], "recovered retained JSONL byte count differs")
    _require(_sha256_bytes(candidate_index) == index_declaration["sha256"], "recovered retained JSONL SHA-256 differs")
    _require(len(candidate_payload) == payload_declaration["bytes"], "recovered retained payload byte count differs")
    _require(_sha256_bytes(candidate_payload) == payload_declaration["sha256"], "recovered retained payload SHA-256 differs")

    target_directory = root / "retained_reference"
    if os.path.lexists(target_directory):
        _require(not _is_link_or_reparse(target_directory), "retained_reference is a link/reparse point")
        _require(target_directory.is_dir(), "retained_reference exists but is not a directory")
    else:
        target_directory.mkdir()
    target_directory = _require_existing_no_reparse_descendant(
        target_directory, root=root, label="retained_reference directory", directory=True
    )
    _commit_exact(
        target_directory / "tensors.jsonl",
        candidate_index,
        root=target_directory,
        label="retained JSONL target",
    )
    _commit_exact(
        target_directory / "tensors.bin",
        candidate_payload,
        root=target_directory,
        label="retained payload target",
    )

    result = {
        "schema": "rankbounds-retained-reference-recovery-v1",
        "status": "pass",
        "scientific_values_invented": False,
        "manifest_sha256": manifest_sha256,
        "method": "authenticated callback payload slice concatenation using the pinned shared bounded_writer serialization contract",
        "writer_source": "src/llama_ranktrace_k2/trace-writer.cpp::bounded_writer::write_one",
        "writer_source_sha256": writer_sha256,
        "llama_cpp_commit": EXPECTED_LLAMA_CPP_COMMIT,
        "recovery_script_sha256": _sha256_file(Path(__file__).resolve(strict=True)),
        "source_raw_files": {
            "tensors.jsonl": {
                "bytes": _declared_raw_file(manifest, "tensors.jsonl")["bytes"],
                "sha256": _declared_raw_file(manifest, "tensors.jsonl")["sha256"],
            },
            "tensors.bin": {
                "bytes": _declared_raw_file(manifest, "tensors.bin")["bytes"],
                "sha256": _declared_raw_file(manifest, "tensors.bin")["sha256"],
            },
        },
        "retained_role_order": list(RETAINED_ROLES),
        "records": records,
        "outputs": {
            "retained_reference/tensors.jsonl": {
                "bytes": len(candidate_index),
                "sha256": _sha256_bytes(candidate_index),
            },
            "retained_reference/tensors.bin": {
                "bytes": len(candidate_payload),
                "sha256": _sha256_bytes(candidate_payload),
            },
        },
    }
    if report_path is not None:
        report_target = _require_safe_file_target(
            report_path, root=provenance_root, label="recovery provenance report"
        )
        protected = {
            manifest_path,
            root / "tensors.jsonl",
            root / "tensors.bin",
            target_directory / "tensors.jsonl",
            target_directory / "tensors.bin",
            writer_path,
            Path(__file__).resolve(strict=True),
        }
        _require(report_target not in protected, "recovery report aliases protected evidence")
        report_bytes = (
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        _commit_exact(
            report_target,
            report_bytes,
            root=provenance_root,
            label="recovery provenance report",
            allow_existing_json_equivalence=True,
        )
    _require(_sha256_file(manifest_path) == EXPECTED_MANIFEST_SHA256, "manifest changed during recovery")
    _validate_source_file(root, manifest, "tensors.jsonl")
    _validate_source_file(root, manifest, "tensors.bin")
    _require(
        _sha256_file(target_directory / "tensors.jsonl") == index_declaration["sha256"],
        "retained JSONL changed after recovery",
    )
    _require(
        _sha256_file(target_directory / "tensors.bin") == payload_declaration["sha256"],
        "retained payload changed after recovery",
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-directory", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args(argv)
    result = recover(arguments.capture_directory, arguments.report)
    print(json.dumps(result["outputs"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

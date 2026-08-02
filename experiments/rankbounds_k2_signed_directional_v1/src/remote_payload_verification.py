"""Exact byte verification for payloads staged on persistent RunPod storage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


class PayloadVerificationError(RuntimeError):
    pass


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def _sha256(path: Path, chunk_bytes: int = 8 << 20) -> tuple[str, int]:
    before = path.stat()
    if not path.is_file() or path.is_symlink():
        raise PayloadVerificationError(f"payload is not a regular file: {path}")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
            size += len(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise PayloadVerificationError(f"payload changed during verification: {path}")
    if size != after.st_size:
        raise PayloadVerificationError(f"short payload read: {path}")
    return digest.hexdigest(), size


def trace_manifest_from_declared(
    declared: Mapping[str, Any], *, corpus_prefix: str
) -> dict[str, Any]:
    prefix = corpus_prefix.replace("\\", "/").strip("/") + "/"
    source = declared.get("trace_corpus")
    if not isinstance(source, Mapping) or not isinstance(source.get("files"), list):
        raise PayloadVerificationError("declared input has no trace-corpus file inventory")
    rows: list[dict[str, Any]] = []
    for record in source["files"]:
        full = str(record.get("relative_path", "")).replace("\\", "/").strip("/")
        if not full.startswith(prefix):
            raise PayloadVerificationError(f"trace inventory path escapes corpus: {full}")
        relative = full[len(prefix) :]
        if not relative or relative.startswith("../"):
            raise PayloadVerificationError(f"invalid trace relative path: {relative}")
        rows.append(
            {
                "relative_path": relative,
                "bytes": int(record["bytes"]),
                "sha256": str(record["sha256"]).lower(),
            }
        )
    rows.sort(key=lambda row: str(row["relative_path"]).casefold())
    if len({row["relative_path"].casefold() for row in rows}) != len(rows):
        raise PayloadVerificationError("trace manifest contains duplicate paths")
    return {
        "schema": "rankbounds-k2-remote-tree-manifest-v1",
        "kind": "immutable_trace_corpus",
        "file_count": len(rows),
        "total_bytes": sum(int(row["bytes"]) for row in rows),
        "aggregate_sha256": hashlib.sha256(_canonical(rows)).hexdigest(),
        "files": rows,
    }


def verify_tree(root: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    root = root.resolve(strict=True)
    expected = manifest.get("files")
    if not isinstance(expected, list) or not expected:
        raise PayloadVerificationError("remote manifest is empty")
    observed_paths = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    )
    expected_paths = sorted(str(row["relative_path"]) for row in expected)
    missing = sorted(set(expected_paths) - set(observed_paths))
    extra = sorted(set(observed_paths) - set(expected_paths))
    failures: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    if missing:
        failures.append({"kind": "missing_files", "paths": missing})
    if extra:
        failures.append({"kind": "extra_files", "paths": extra})
    for record in expected:
        relative = str(record["relative_path"])
        path = root / Path(relative)
        if not path.is_file() or path.is_symlink():
            continue
        digest, size = _sha256(path)
        status = "pass" if size == int(record["bytes"]) and digest == str(record["sha256"]) else "fail"
        row = {"relative_path": relative, "bytes": size, "sha256": digest, "status": status}
        rows.append(row)
        if status != "pass":
            failures.append(
                {
                    "kind": "file_mismatch",
                    **row,
                    "expected_bytes": int(record["bytes"]),
                    "expected_sha256": str(record["sha256"]),
                }
            )
    aggregate = hashlib.sha256(_canonical(rows)).hexdigest()
    return {
        "schema": "rankbounds-k2-remote-tree-verification-v1",
        "root": str(root),
        "status": "pass" if not failures and len(rows) == len(expected) else "blocked",
        "file_count": len(rows),
        "total_bytes": sum(int(row["bytes"]) for row in rows),
        "observed_rows_aggregate_sha256": aggregate,
        "files": rows,
        "failures": failures,
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-trace-manifest")
    prepare.add_argument("--declared-inputs", required=True, type=Path)
    prepare.add_argument("--corpus-prefix", required=True)
    prepare.add_argument("--output", required=True, type=Path)
    verify = subparsers.add_parser("verify-tree")
    verify.add_argument("--root", required=True, type=Path)
    verify.add_argument("--manifest", required=True, type=Path)
    verify.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "prepare-trace-manifest":
        declared = json.loads(args.declared_inputs.read_text(encoding="utf-8-sig"))
        result = trace_manifest_from_declared(declared, corpus_prefix=args.corpus_prefix)
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        result = verify_tree(args.root, manifest)
    _write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("schema", "file_count", "total_bytes", "status") if key in result}, sort_keys=True))
    return 0 if result.get("status", "pass") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

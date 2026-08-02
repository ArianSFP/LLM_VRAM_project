"""Freeze the implementation/environment before test-result analysis.

Backend capture may already have written unopened test shards. This freeze is
intentionally created only after analysis implementation stabilizes and before
any test tensor/logit decoding. It binds all local evaluation code, the frozen
runner and integrity preflight, the Python executable, and the complete
importable NumPy package tree (excluding runtime bytecode caches).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Iterable, Sequence

import numpy as np


FREEZE_SCHEMA = "rankbounds-token-certification-implementation-freeze-v1"
DEFAULT_MANIFEST = "config/evaluation_implementation_freeze.json"
EXPLICIT_CODE_FILES = (
    "src/backend_contract.py",
    "src/capture_set_integrity.py",
    "src/implementation_freeze.py",
    "scripts/run_frozen_main_evaluation.ps1",
)
REQUIRED_RANKBOUNDS_MODULES = frozenset(
    (
        "src/rankbounds_nvme/bounds.py",
        "src/rankbounds_nvme/gguf.py",
        "src/rankbounds_nvme/q8_store.py",
        "src/rankbounds_nvme/raw_capture.py",
        "src/rankbounds_nvme/trace_v2.py",
    )
)


class ImplementationFreezeError(ValueError):
    """Raised when implementation identity differs from the freeze."""


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _inside(root: Path, value: Path, field: str) -> Path:
    root = root.resolve()
    value = value.resolve()
    try:
        value.relative_to(root)
    except ValueError as exc:
        raise ImplementationFreezeError(f"{field} escapes WORK_DIR") from exc
    return value


def _entry(root: Path, path: Path) -> dict[str, Any]:
    resolved = _inside(root, path, "implementation file")
    if not resolved.is_file() or resolved.is_symlink():
        raise ImplementationFreezeError(
            f"Implementation file is absent or symbolic: {resolved}"
        )
    return {
        "path": resolved.relative_to(root).as_posix(),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def implementation_paths(work_dir: Path | str) -> tuple[Path, ...]:
    root = Path(work_dir).resolve()
    paths = {root / value for value in EXPLICIT_CODE_FILES}
    token_root = root / "src" / "token_certification"
    rankbounds_root = root / "src" / "rankbounds_nvme"
    if not token_root.is_dir() or not rankbounds_root.is_dir():
        raise ImplementationFreezeError("Evaluation source packages are absent")
    paths.update(token_root.glob("*.py"))
    # Bind the complete copied math/trace package, which is safer than trying
    # to maintain a hand-written transitive import list.
    paths.update(rankbounds_root.glob("*.py"))
    relative = {path.relative_to(root).as_posix() for path in paths}
    missing = sorted(REQUIRED_RANKBOUNDS_MODULES - relative)
    if missing:
        raise ImplementationFreezeError(
            "Required copied math modules are absent: " + ", ".join(missing)
        )
    return tuple(sorted(paths, key=lambda path: path.relative_to(root).as_posix()))


def _tree_digest(entries: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for entry in sorted(entries, key=lambda value: str(value["path"])):
        digest.update(str(entry["path"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(entry["bytes"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(entry["sha256"]).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _numpy_identity() -> dict[str, Any]:
    init_path = Path(np.__file__).resolve()
    package_root = init_path.parent
    entries: list[dict[str, Any]] = []
    for path in package_root.rglob("*"):
        if (
            not path.is_file()
            or "__pycache__" in path.parts
            or path.suffix.lower() in (".pyc", ".pyo")
        ):
            continue
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(package_root).as_posix()
        except ValueError as exc:
            raise ImplementationFreezeError(
                f"NumPy package contains an escaping link: {path}"
            ) from exc
        entries.append(
            {
                "path": relative,
                "bytes": resolved.stat().st_size,
                "sha256": _sha256(resolved),
            }
        )
    if not entries:
        raise ImplementationFreezeError("Imported NumPy package tree is empty")
    return {
        "version": np.__version__,
        "package_root": str(package_root),
        "file_count": len(entries),
        "total_bytes": sum(int(entry["bytes"]) for entry in entries),
        "tree_sha256": _tree_digest(entries),
        "init_sha256": _sha256(init_path),
        "hash_contract": (
            "SHA-256 over sorted relative_path NUL bytes NUL file_sha256 LF; "
            "__pycache__, .pyc and .pyo excluded"
        ),
    }


def _python_identity() -> dict[str, Any]:
    executable = Path(sys.executable).resolve()
    if not executable.is_file():
        raise ImplementationFreezeError("Python executable is absent")
    return {
        "executable": str(executable),
        "executable_bytes": executable.stat().st_size,
        "executable_sha256": _sha256(executable),
        "version": sys.version,
        "implementation": platform.python_implementation(),
        "cache_tag": sys.implementation.cache_tag,
    }


def build_freeze(work_dir: Path | str) -> dict[str, Any]:
    root = Path(work_dir).resolve()
    files = [_entry(root, path) for path in implementation_paths(root)]
    return {
        "schema": FREEZE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "work_dir": str(root),
        "code_files": files,
        "code_file_count": len(files),
        "code_total_bytes": sum(int(entry["bytes"]) for entry in files),
        "code_tree_sha256": _tree_digest(files),
        "python": _python_identity(),
        "numpy": _numpy_identity(),
        "test_result_analysis_contract": (
            "created before any test tensor/logit decoding; verify before and "
            "after evaluation; any code, Python, or NumPy identity change "
            "invalidates the frozen run"
        ),
    }


def _read_json(path: Path) -> Any:
    def reject_pairs(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ImplementationFreezeError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ImplementationFreezeError(f"Forbidden JSON constant: {value}")
            ),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ImplementationFreezeError(f"Cannot read freeze manifest: {exc}") from exc


def create_freeze(
    work_dir: Path | str,
    manifest_path: Path | str = DEFAULT_MANIFEST,
    *,
    force: bool = False,
) -> dict[str, Any]:
    root = Path(work_dir).resolve()
    path = Path(manifest_path)
    if not path.is_absolute():
        path = root / path
    path = _inside(root, path, "freeze manifest")
    if path != root / DEFAULT_MANIFEST:
        raise ImplementationFreezeError(
            f"Freeze manifest must be WORK_DIR/{DEFAULT_MANIFEST}"
        )
    if path.exists() and not force:
        raise ImplementationFreezeError(
            "Implementation freeze already exists; pass --force only after "
            "intentionally reopening the pre-test freeze"
        )
    payload = build_freeze(root)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return {
        "status": "created",
        "manifest_path": str(path),
        "manifest_sha256": _sha256(path),
        "code_tree_sha256": payload["code_tree_sha256"],
        "python_executable_sha256": payload["python"]["executable_sha256"],
        "numpy_tree_sha256": payload["numpy"]["tree_sha256"],
    }


def verify_freeze(
    work_dir: Path | str,
    manifest_path: Path | str = DEFAULT_MANIFEST,
) -> dict[str, Any]:
    root = Path(work_dir).resolve()
    path = Path(manifest_path)
    if not path.is_absolute():
        path = root / path
    path = _inside(root, path, "freeze manifest")
    if path != root / DEFAULT_MANIFEST or not path.is_file():
        raise ImplementationFreezeError(
            f"Implementation freeze is absent at WORK_DIR/{DEFAULT_MANIFEST}"
        )
    frozen = _read_json(path)
    if not isinstance(frozen, dict) or frozen.get("schema") != FREEZE_SCHEMA:
        raise ImplementationFreezeError("Implementation freeze schema mismatch")
    current_files = [_entry(root, value) for value in implementation_paths(root)]
    frozen_files = frozen.get("code_files")
    if not isinstance(frozen_files, list) or frozen_files != current_files:
        raise ImplementationFreezeError(
            "Evaluation implementation files differ from the freeze"
        )
    code_tree = _tree_digest(current_files)
    if (
        code_tree != frozen.get("code_tree_sha256")
        or len(current_files) != frozen.get("code_file_count")
        or sum(int(entry["bytes"]) for entry in current_files)
        != frozen.get("code_total_bytes")
    ):
        raise ImplementationFreezeError("Evaluation code-tree identity mismatch")
    python = _python_identity()
    if python != frozen.get("python"):
        raise ImplementationFreezeError("Python runtime identity differs from freeze")
    numpy = _numpy_identity()
    if numpy != frozen.get("numpy"):
        raise ImplementationFreezeError("NumPy package identity differs from freeze")
    return {
        "status": "pass",
        "manifest_path": str(path),
        "manifest_sha256": _sha256(path),
        "code_tree_sha256": code_tree,
        "code_file_count": len(current_files),
        "python_executable_sha256": python["executable_sha256"],
        "numpy_version": numpy["version"],
        "numpy_tree_sha256": numpy["tree_sha256"],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create")
    create.add_argument("--work-dir", required=True)
    create.add_argument("--manifest", default=DEFAULT_MANIFEST)
    create.add_argument("--force", action="store_true")
    verify = subparsers.add_parser("verify")
    verify.add_argument("--work-dir", required=True)
    verify.add_argument("--manifest", default=DEFAULT_MANIFEST)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "create":
            result = create_freeze(
                args.work_dir, args.manifest, force=args.force
            )
        else:
            result = verify_freeze(args.work_dir, args.manifest)
    except (OSError, ImplementationFreezeError) as exc:
        print(f"implementation_freeze failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

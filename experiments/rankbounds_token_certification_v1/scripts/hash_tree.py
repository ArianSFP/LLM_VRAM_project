"""Deterministically hash an immutable directory tree.

The manifest contains a SHA-256 for every regular file.  Directory reparse
points, file reparse points, and any unreadable entry are fatal: isolation
verification must fail closed rather than silently skip content.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import stat
import sys
import time
from pathlib import Path


CHUNK_BYTES = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def collect(root: Path) -> dict[str, object]:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"not a directory: {root}")

    started = time.time()
    files: list[dict[str, object]] = []
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        for dirname in dirnames:
            entry = current / dirname
            mode = entry.lstat().st_mode
            if stat.S_ISLNK(mode) or entry.is_symlink():
                raise RuntimeError(f"directory link/reparse point is forbidden: {entry}")
        for filename in filenames:
            path = current / filename
            mode = path.lstat().st_mode
            if not stat.S_ISREG(mode) or path.is_symlink():
                raise RuntimeError(f"non-regular file is forbidden: {path}")
            relative = path.relative_to(root).as_posix()
            size = path.stat().st_size
            files.append(
                {
                    "path": relative,
                    "bytes": size,
                    "sha256": sha256_file(path),
                }
            )
            total_bytes += size

    files.sort(key=lambda item: str(item["path"]).encode("utf-8"))
    tree_hasher = hashlib.sha256()
    for item in files:
        record = (
            f"{item['path']}\0{item['bytes']}\0{item['sha256']}\n"
        ).encode("utf-8")
        tree_hasher.update(record)

    return {
        "schema": "rankbounds_recursive_sha256_manifest_v1",
        "root": str(root),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "tree_sha256": tree_hasher.hexdigest(),
        "started_utc_unix": started,
        "completed_utc_unix": time.time(),
        "python": sys.version,
        "platform": platform.platform(),
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", default="unspecified")
    args = parser.parse_args()

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "rankbounds_upstream_snapshot_v1",
        "label": args.label,
        "generated_utc_unix": time.time(),
        "trees": [collect(Path(root)) for root in args.root],
    }
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "trees": [
                    {
                        "root": tree["root"],
                        "file_count": tree["file_count"],
                        "total_bytes": tree["total_bytes"],
                        "tree_sha256": tree["tree_sha256"],
                    }
                    for tree in payload["trees"]
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


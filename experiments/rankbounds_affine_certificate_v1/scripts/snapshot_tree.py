"""Deterministically hash a filesystem tree without following reparse points."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time


CHUNK_BYTES = 16 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def is_excluded(relative: str, exclusions: tuple[str, ...]) -> bool:
    normalized = relative.replace("\\", "/").strip("/")
    return any(
        normalized == prefix or normalized.startswith(prefix + "/")
        for prefix in exclusions
    )


def snapshot(
    root: Path, exclusions: tuple[str, ...], label: str
) -> dict[str, object]:
    started = time.perf_counter()
    files: list[dict[str, object]] = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        relative_directory = directory_path.relative_to(root).as_posix()
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not is_excluded(
                (Path(relative_directory) / name).as_posix(), exclusions
            )
            and not (directory_path / name).is_symlink()
        )
        for name in sorted(filenames):
            path = directory_path / name
            relative = path.relative_to(root).as_posix()
            if is_excluded(relative, exclusions):
                continue
            if path.is_symlink():
                raise RuntimeError(f"Refusing to hash symlink/reparse file: {path}")
            stat = path.stat()
            files.append(
                {
                    "path": relative,
                    "bytes": stat.st_size,
                    "sha256": sha256_file(path),
                }
            )
    files.sort(key=lambda item: str(item["path"]))
    tree_digest = hashlib.sha256()
    for item in files:
        tree_digest.update(
            (
                f"{item['path']}\0{item['bytes']}\0{item['sha256']}\n"
            ).encode("utf-8")
        )
    return {
        "schema": "rankbounds_affine_certificate.tree_snapshot.v1",
        "label": label,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "excluded_prefixes": list(exclusions),
        "file_count": len(files),
        "total_bytes": sum(int(item["bytes"]) for item in files),
        "tree_sha256": tree_digest.hexdigest(),
        "elapsed_seconds": time.perf_counter() - started,
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--exclude", action="append", default=[])
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite snapshot: {output}")
    payload = snapshot(
        root,
        tuple(
            sorted(
                {
                    value.replace("\\", "/").strip("/")
                    for value in args.exclude
                    if value.strip("/")
                }
            )
        ),
        args.label,
    )
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(output)
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "label",
                    "file_count",
                    "total_bytes",
                    "tree_sha256",
                    "elapsed_seconds",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

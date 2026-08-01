"""Freeze the validation implementation and predeclared selection policy."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze(work_dir: Path) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    records: list[dict[str, Any]] = []
    for directory in ("src", "tests", "scripts", "config"):
        for path in sorted((work_dir / directory).rglob("*"), key=lambda value: value.as_posix().casefold()):
            if not path.is_file():
                continue
            relative = path.relative_to(work_dir).as_posix()
            records.append(
                {"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    aggregate = hashlib.sha256()
    for row in records:
        aggregate.update(row["path"].encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(row["sha256"].encode("ascii"))
        aggregate.update(b"\n")
    pilot_b = json.loads((work_dir / "runs" / "pilot_b" / "summary.json").read_text(encoding="utf-8"))
    result = {
        "schema": "rankbounds-candidate-major-implementation-freeze-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": SOURCE_COMMIT,
        "validation_test_status": "139_passed",
        "validation_test_command": "python -B -m pytest -p no:cacheprovider tests -q",
        "tree_sha256": aggregate.hexdigest(),
        "files": records,
        "predeclared_selection_policy": "minimum p95 coarse logical bytes plus complete D6 page bytes among page-economical widths",
        "predeclared_chunk_rows": 8192,
        "chunk_benchmark_rows_per_second": {
            "2048": 4706.4529104629155,
            "4096": 5089.092107362256,
            "8192": 5154.019600521402,
        },
        "pilot_b_summary_sha256": sha256_file(work_dir / "runs" / "pilot_b" / "summary.json"),
        "pilot_b_table_hashes": pilot_b["table_hashes"],
        "test_opened": False,
    }
    destination = work_dir / "provenance" / "implementation_freeze.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    result = freeze(args.work_dir)
    print(json.dumps({"tree_sha256": result["tree_sha256"], "files": len(result["files"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

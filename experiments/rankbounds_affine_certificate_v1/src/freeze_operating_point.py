"""Freeze one validation-selected operating point without opening test data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


WORK_DIR = Path(__file__).resolve().parents[1]
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
SOURCE_COMMIT = "330917c6e998a821d75c1943feef735595e513a5"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def code_tree_hash() -> tuple[str, dict[str, str]]:
    files = sorted(
        [
            *WORK_DIR.glob("src/*.py"),
            *WORK_DIR.glob("scripts/*.ps1"),
            *WORK_DIR.glob("tests/*.py"),
        ],
        key=lambda path: path.relative_to(WORK_DIR).as_posix(),
    )
    entries = {
        path.relative_to(WORK_DIR).as_posix(): sha256_file(path) for path in files
    }
    digest = hashlib.sha256()
    for relative, value in entries.items():
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest(), entries


def table_hashes() -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(WORK_DIR.glob("runs/*/tables/*.csv")):
        relative = path.relative_to(WORK_DIR).as_posix()
        if "/frozen_test/" not in f"/{relative}/":
            result[relative] = sha256_file(path)
    return result


def trace_hash() -> str:
    path = WORK_DIR / "runs/gap_decomposition/tables/token_gap_decomposition.csv"
    if not path.is_file():
        return ""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("trace_sha"):
                return row["trace_sha"]
    return ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selection",
        type=Path,
        default=WORK_DIR / "artifacts/validation_selected_operating_point.json",
    )
    parser.add_argument("--force-blocked-freeze", action="store_true")
    args = parser.parse_args()
    if args.selection.is_file():
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
    else:
        selection = {
            "selected": False,
            "test_authorized": False,
            "stop_rule_outcome": "validation_selection_artifact_missing",
            "reason": "no validation operating point was supplied",
        }

    required_passes = [
        bool(selection.get("passes_clearance_threshold")),
        bool(selection.get("passes_rank_threshold")),
        bool(selection.get("passes_economics_threshold")),
        bool(selection.get("passes_containment_threshold")),
    ]
    authorized = (
        bool(selection.get("selected"))
        and bool(selection.get("test_authorized", True))
        and all(required_passes)
    )
    code_hash, code_files = code_tree_hash()
    frozen = {
        "schema": "rankbounds-affine-frozen-operating-point-v1",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "trace_sha256": trace_hash(),
        "code_tree_sha256": code_hash,
        "train_validation_table_sha256": table_hashes(),
        "selection": selection,
        "selected_method": selection.get("selected_method"),
        "selected_right_rank": selection.get("selected_right_rank"),
        "selected_output_rank": selection.get("selected_output_rank"),
        "selected_block_structure": selection.get("selected_block_structure"),
        "selected_generator_structure": selection.get("selected_generator_structure"),
        "selected_coefficient_precision": selection.get("selected_coefficient_precision"),
        "selected_competitor_count": selection.get("selected_competitor_count", 2),
        "stop_rule_outcome": selection.get(
            "stop_rule_outcome",
            "validation_thresholds_passed" if authorized else "validation_thresholds_not_passed",
        ),
        "test_authorized": authorized,
        "test_evaluated": False,
    }
    target = WORK_DIR / "config/frozen_operating_point.json"
    write_json(target, frozen)
    frozen_hash = sha256_file(target)
    freeze_manifest = {
        "schema": "rankbounds-affine-implementation-freeze-v1",
        "frozen_operating_point_sha256": frozen_hash,
        "test_authorized": authorized,
        "code_tree_sha256": code_hash,
        "code_file_sha256": code_files,
        "selection_path": (
            str(args.selection.resolve()) if args.selection.is_file() else None
        ),
    }
    write_json(WORK_DIR / "provenance/implementation_freeze.json", freeze_manifest)
    print(
        json.dumps(
            {
                "frozen_path": str(target),
                "sha256": frozen_hash,
                "test_authorized": authorized,
                "stop_rule_outcome": frozen["stop_rule_outcome"],
            },
            sort_keys=True,
        )
    )
    if not authorized and not args.force_blocked_freeze:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


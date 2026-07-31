from __future__ import annotations

import json
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
PROVENANCE = WORK_DIR / "provenance"


def _manifest(name: str) -> dict[str, object]:
    return json.loads((PROVENANCE / name).read_text(encoding="utf-8-sig"))


def _unreadable_signature(manifest: dict[str, object]) -> list[tuple[str, str, str]]:
    entries = manifest.get("unreadable_entries", [])
    assert isinstance(entries, list)
    return sorted(
        (
            str(entry["path"]),
            str(entry["kind"]),
            str(entry["error_type"]),
        )
        for entry in entries
    )


@pytest.mark.parametrize(
    ("before_name", "after_name"),
    [
        ("source_before.json", "source_after.json"),
        ("trace_source_before.json", "trace_source_after.json"),
        ("repository_outside_before.json", "repository_outside_after.json"),
    ],
)
def test_final_accessible_tree_matches_clean_before_manifest(
    before_name: str, after_name: str
) -> None:
    """Fail if any readable pre-existing file changed.

    Pre-existing ACL-inaccessible cache directories are compared by stable
    path/error signature.  This test deliberately does not claim their
    inaccessible contents were hashed.
    """

    before = _manifest(before_name)
    after = _manifest(after_name)
    assert before["tree_sha256"] == after["tree_sha256"]
    assert before["file_count"] == after["file_count"]
    assert before["total_bytes"] == after["total_bytes"]
    assert _unreadable_signature(before) == _unreadable_signature(after)


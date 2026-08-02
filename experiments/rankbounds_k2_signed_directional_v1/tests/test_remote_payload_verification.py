import hashlib
import json
from pathlib import Path

from src.remote_payload_verification import trace_manifest_from_declared, verify_tree


def test_manifest_and_exact_tree_verification(tmp_path: Path):
    root = tmp_path / "corpus"
    (root / "a").mkdir(parents=True)
    payload = b"genuine bytes"
    (root / "a" / "x.bin").write_bytes(payload)
    prefix = "experiments/source/traces/corpus"
    declared = {
        "trace_corpus": {
            "files": [
                {
                    "relative_path": f"{prefix}/a/x.bin",
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            ]
        }
    }
    manifest = trace_manifest_from_declared(declared, corpus_prefix=prefix)
    result = verify_tree(root, manifest)
    assert result["status"] == "pass"
    assert result["file_count"] == 1


def test_changed_or_extra_file_blocks(tmp_path: Path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "x").write_bytes(b"wrong")
    manifest = {
        "files": [
            {
                "relative_path": "x",
                "bytes": 5,
                "sha256": hashlib.sha256(b"right").hexdigest(),
            }
        ]
    }
    result = verify_tree(root, manifest)
    assert result["status"] == "blocked"
    (root / "extra").write_bytes(b"extra")
    assert verify_tree(root, manifest)["status"] == "blocked"

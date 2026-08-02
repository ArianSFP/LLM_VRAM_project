from __future__ import annotations

import json
from pathlib import Path


WORK = Path(__file__).resolve().parents[1]


def test_authenticated_gguf_geometry_is_complete() -> None:
    payload = json.loads((WORK / "provenance" / "model_geometry.json").read_text(encoding="utf-8"))
    assert payload["status"] == "pass"
    assert payload["metadata"]["qwen35moe.block_count"] == 40
    assert payload["metadata"]["qwen35moe.expert_count"] == 256
    assert payload["metadata"]["qwen35moe.expert_used_count"] == 8
    assert payload["metadata"]["qwen35moe.embedding_length"] == 2048
    assert payload["metadata"]["qwen35moe.expert_feed_forward_length"] == 512
    assert payload["output_tensor"]["logical_matrix_shape"] == [248320, 2048]
    assert len(payload["routed_tensors"]) == 120
    assert all(row["status"] == "pass" for row in payload["routed_tensors"])
    assert payload["test_opened"] is False

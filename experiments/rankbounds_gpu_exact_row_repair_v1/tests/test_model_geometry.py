from pathlib import Path

from src.model_geometry import EXPECTED


def test_expected_geometry_is_exact() -> None:
    assert EXPECTED == {
        "architecture": "qwen35moe",
        "layers": 40,
        "experts": 256,
        "selected_experts": 8,
        "hidden_width": 2048,
        "expert_intermediate_width": 512,
    }

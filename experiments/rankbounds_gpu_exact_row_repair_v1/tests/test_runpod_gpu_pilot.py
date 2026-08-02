from __future__ import annotations

import ast
from pathlib import Path


WORK_DIR = Path(__file__).resolve().parents[1]
PILOT = WORK_DIR / "src" / "runpod_gpu_pilot.py"
EXPORTER = WORK_DIR / "src" / "export_gpu_pilot_inputs.py"


def test_deployment_pilot_has_no_numpy_expert_arithmetic() -> None:
    tree = ast.parse(PILOT.read_text(encoding="utf-8"))
    forbidden = {"dot", "matmul", "einsum", "inner", "vdot", "tensordot"}
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id in {"np", "numpy"}:
                calls.append(node.func.attr)
    assert not (set(calls) & forbidden)


def test_cuda_fail_closed_and_diagnostic_boundary_are_explicit() -> None:
    source = PILOT.read_text(encoding="utf-8")
    assert "if not torch.cuda.is_available()" in source
    assert "fail closed rather than run expert arithmetic on CPU" in source
    assert "GRADE A GPU numerical diagnostic" in source
    assert "not directed-rounding certificates" in source
    assert "torch.nonzero" in source


def test_exporter_is_static_pack_only() -> None:
    source = EXPORTER.read_text(encoding="utf-8")
    assert "cpu_expert_matrix_arithmetic\": False" in source


def test_mixed_vector_is_not_seeded_from_target_and_fallback_is_merged() -> None:
    source = PILOT.read_text(encoding="utf-8")
    assert "mixed_h = q8_target_word.clone()" not in source
    assert "mixed_h = torch.empty_like(q8_target_word)" in source
    assert "assigned_h = torch.zeros_like(previous_h)" in source
    assert "mixed_h[layer_index].index_copy_(0, row_indices, sparse_words)" in source
    assert "sealed/repaired CUDA merge omitted a hidden coordinate" in source
    for forbidden in ("np.dot", "np.matmul", "np.einsum", "@ activations"):
        assert forbidden not in source


def test_remote_runner_is_bounded_to_remote_work_directory() -> None:
    source = (WORK_DIR / "scripts" / "run_runpod_gpu_pilot.sh").read_text(encoding="utf-8")
    assert "work_dir=/workspace/projects/rankbounds_gpu_exact_row_repair_v1" in source
    assert "python -B" in source
    assert "PYTHONDONTWRITEBYTECODE=1" in source
    assert "tmux" not in source  # tmux owns this whole runner; no nested sessions

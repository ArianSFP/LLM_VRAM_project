from __future__ import annotations

import pytest

from src.gpu_execution_model import (
    DEFAULT_CALL_GRAPH,
    KERNEL_CONTRACTS,
    CallGraphNode,
    arithmetic_counts,
    execution_manifest,
    no_cpu_matmul_audit,
    validate_kernel_launch_contracts,
)


def test_declared_runtime_has_no_cpu_expert_arithmetic() -> None:
    audit = no_cpu_matmul_audit(DEFAULT_CALL_GRAPH)
    assert audit.passed
    assert audit.violations == ()


def test_cpu_row_dot_is_a_blocking_violation() -> None:
    audit = no_cpu_matmul_audit(
        DEFAULT_CALL_GRAPH
        + (CallGraphNode("bad_reference", "CPU", "expert residual row dot", True),)
    )
    assert not audit.passed
    assert "expert residual row dot" in audit.violations[0]

    # The string classifier prevents a falsely labelled CPU arithmetic node
    # from bypassing the audit merely by setting expert_arithmetic=False.
    mislabeled = no_cpu_matmul_audit(
        (CallGraphNode("bad_label", "CPU", "authoritative expert row dot", False),)
    )
    assert not mislabeled.passed


def test_every_kernel_is_layer_scoped_not_row_scoped() -> None:
    assert validate_kernel_launch_contracts(KERNEL_CONTRACTS) == ()
    assert execution_manifest()["contract_valid"] is True


def test_authoritative_fallback_is_bound_to_dynamic_q8_activation() -> None:
    kernels = {kernel.kernel_id: kernel for kernel in KERNEL_CONTRACTS}
    assert any("dynamic-Q8_0 activation codes/scales" in value for value in kernels["K1"].outputs)
    assert any("dynamic-Q8_0 activation codes/scales" in value for value in kernels["K5"].inputs)


def test_arithmetic_geometry_and_survivor_monotonicity() -> None:
    counts = arithmetic_counts(block_width=32, d4_rows=100, d6_rows=20, q8_rows=3)
    assert counts["k1_coefficient_products"] == 8 * 2048 * 512
    assert counts["k2_norm_terms_r0"] == 8 * 2048 * 16
    assert counts["k5_q8_coefficient_products"] == 3 * 8 * 512
    with pytest.raises(ValueError, match="monotone"):
        arithmetic_counts(block_width=32, d4_rows=10, d6_rows=20, q8_rows=3)

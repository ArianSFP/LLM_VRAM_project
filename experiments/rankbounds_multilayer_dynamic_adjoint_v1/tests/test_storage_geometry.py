from __future__ import annotations

from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.expert_basis_database import (
    ModelGeometry,
    aggregate_rank,
    assert_closed_form,
    database_inventory,
    projection_coefficient_count,
)


def test_expert_projection_storage_closed_form() -> None:
    geometry = ModelGeometry()
    rank = 8
    assert projection_coefficient_count(geometry, "gate", rank) == 40 * 256 * 2048 * rank
    assert projection_coefficient_count(geometry, "up", rank) == 40 * 256 * 2048 * rank
    assert projection_coefficient_count(geometry, "down", rank) == 40 * 256 * 512 * rank
    rows = database_inventory(geometry, [rank], scalar_bits=16)
    total = aggregate_rank(rows)[0]
    assert_closed_form(geometry, rank, total["rtb_coefficients"])
    assert total["rtb_coefficients"] == 40 * 256 * (2048 + 2048 + 512) * rank
    assert total["logical_bytes"] > total["coefficient_bytes"]

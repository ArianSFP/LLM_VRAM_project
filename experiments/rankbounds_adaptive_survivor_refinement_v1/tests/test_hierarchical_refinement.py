from __future__ import annotations

import importlib.util
from pathlib import Path


PATH = Path(__file__).resolve().parents[1] / "src" / "hierarchical_refinement.py"
SPEC = importlib.util.spec_from_file_location("adaptive_hierarchy", PATH)
assert SPEC is not None and SPEC.loader is not None
hierarchy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hierarchy)


def test_survivor_refinement_reads_only_current_survivors() -> None:
    references = {256: (2, 3), 128: (3,)}
    final, rows, logical, expert_pages, route_pages = hierarchy.refine_survivors(
        (1, 2, 3), references, (512, 256, 128)
    )
    assert final == (3,)
    assert rows[0]["survivors_entering"] == 3
    assert rows[1]["survivors_entering"] == 2
    expected = hierarchy.survivor_refinement_cost(3, 256)["logical_bytes"]
    expected += hierarchy.survivor_refinement_cost(2, 128)["logical_bytes"]
    assert logical == expected
    assert expert_pages >= route_pages


def test_refinement_stops_when_certified() -> None:
    final, rows, *_ = hierarchy.refine_survivors(
        (1,), {256: (), 128: ()}, (512, 256, 128)
    )
    assert final == ()
    assert len(rows) == 1


def test_finer_norm_can_cost_less_than_d4_for_same_survivors() -> None:
    # One width-32 metadata row costs 512 bytes; one D4 pair costs 2,112.
    assert hierarchy.survivor_refinement_cost(1, 32)["logical_bytes"] == 512
    assert hierarchy.survivor_refinement_cost(1, 32)["logical_bytes"] < 2112


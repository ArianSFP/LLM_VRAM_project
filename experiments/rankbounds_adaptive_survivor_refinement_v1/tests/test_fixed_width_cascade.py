from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "fixed_width_cascade.py"
SPEC = importlib.util.spec_from_file_location("adaptive_fixed_width", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
fixed = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixed)


def test_coarse_cost_excludes_runtime_resident_base_scores() -> None:
    values, logical, pages, extents = fixed._coarse_cost(512)
    assert values == (248_320 - 1) * 8
    assert logical == values * 4
    assert logical == 7_946_208
    assert pages * 4096 >= logical
    assert extents * 65_536 >= logical


def test_branch_commit_and_inherited_result_commit_are_distinct() -> None:
    assert fixed.SOURCE_BRANCH_COMMIT == "2258680e8fe888429012ff5741b54bef45ef2144"
    assert fixed.SOURCE_RESULT_COMMIT == "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
    assert fixed.SOURCE_BRANCH_COMMIT != fixed.SOURCE_RESULT_COMMIT


def test_finer_full_scan_costs_more_even_if_it_has_fewer_survivors() -> None:
    assert fixed._coarse_cost(512)[1] < fixed._coarse_cost(256)[1]
    assert fixed._coarse_cost(256)[1] < fixed._coarse_cost(128)[1]
    assert fixed._coarse_cost(128)[1] < fixed._coarse_cost(64)[1]
    assert fixed._coarse_cost(64)[1] < fixed._coarse_cost(32)[1]


def test_first_stage_reports_early_stop() -> None:
    class Replay:
        initial = (1,)
        after_d4 = ()
        after_d6 = ()
        after_exact = ()

    assert fixed.first_stage(Replay()) == "D4"

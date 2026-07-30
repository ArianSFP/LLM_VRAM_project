from pathlib import Path
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = WORK_DIR.parent / "rankbounds_token_certification_v1"
sys.path.insert(0, str(WORK_DIR / "src"))

import genuine_screens as screens


@pytest.fixture(scope="module", autouse=True)
def safe_bounds() -> None:
    screens._configure_safe_bounds(SOURCE_DIR, WORK_DIR)


@pytest.mark.parametrize("width", screens.BLOCK_WIDTHS)
def test_safe_blockwise_bound_contains_direct_scalar(width: int) -> None:
    generator = np.random.default_rng(20260730 + width)
    v = generator.normal(size=512)
    x = generator.normal(size=512)
    bound, contributions, signed = screens._block_bound(v, x, width, sound=True)
    assert np.isfinite(bound)
    assert bound >= abs(float(v @ x))
    assert bound >= abs(float(np.sum(signed)))
    assert contributions.shape == (512 // width,)


def test_width_one_not_above_safe_global_cauchy() -> None:
    generator = np.random.default_rng(17)
    v = generator.normal(size=512)
    x = generator.normal(size=512)
    block, _, _ = screens._block_bound(v, x, 1, sound=True)
    global_bound = screens._product_up(screens._l2(v), screens._l2(x))
    assert block <= global_bound


def test_test_split_is_rejected_before_filesystem_access() -> None:
    with pytest.raises(ValueError, match="test is forbidden"):
        screens._trace_paths(Path("path-does-not-need-to-exist"), "test")


def test_source_and_work_must_be_separate() -> None:
    assert SOURCE_DIR.resolve() != WORK_DIR.resolve()
    assert SOURCE_DIR.resolve() not in WORK_DIR.resolve().parents

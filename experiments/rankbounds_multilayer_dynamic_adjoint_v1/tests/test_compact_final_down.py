from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


WORK = Path(__file__).resolve().parents[1]
SOURCE = WORK.parent / "rankbounds_adaptive_survivor_refinement_v1"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_float16_upward_edge_library_is_never_downward() -> None:
    codec = _load("rb_multilayer_compact_codec_test", SOURCE / "src" / "compact_norms.py")
    smallest = float(np.nextafter(np.float16(0), np.float16(np.inf)))
    maximum = float(np.finfo(np.float16).max)
    reference = np.asarray(
        [
            0.0,
            np.nextafter(0.0, 1.0),
            smallest / 2.0,
            smallest,
            np.nextafter(smallest, np.inf),
            1.0,
            np.nextafter(1.0, np.inf),
            maximum,
            np.nextafter(maximum, np.inf),
            np.inf,
        ],
        dtype=np.float64,
    )
    decoded = codec.decode_float16_upper(codec.encode_float16_upper(reference))
    assert decoded[0] == 0.0
    assert np.all(decoded >= reference)
    assert np.isinf(decoded[-2:]).all()


def test_float16_upward_repairs_round_to_nearest_ties() -> None:
    codec = _load("rb_multilayer_compact_codec_tie_test", SOURCE / "src" / "compact_norms.py")
    lower = np.float16(1.0)
    upper = np.nextafter(lower, np.float16(np.inf), dtype=np.float16)
    midpoint = (float(lower) + float(upper)) / 2.0
    values = np.asarray([midpoint, np.nextafter(midpoint, np.inf)], dtype=np.float64)
    decoded = codec.decode_float16_upper(codec.encode_float16_upper(values))
    assert np.all(decoded >= values)
    assert np.all(decoded == float(upper))


def test_compact_coarse_cost_accounts_exactly_eight_streams() -> None:
    runner = _load(
        "rb_multilayer_compact_runner_cost_test", WORK / "src" / "compact_final_down.py"
    )
    f32 = runner.coarse_cost("FLOAT32_UPWARD")
    f16 = runner.coarse_cost("FLOAT16_UPWARD")
    assert f32["payload_bytes"] == 8 * (runner.V - 1) * 4
    assert f16["payload_bytes"] == 8 * (runner.V - 1) * 2
    assert f16["header_bytes"] == f32["header_bytes"] == 8 * runner.STREAM_HEADER
    assert f16["page_bytes"] % runner.PAGE == 0
    assert f16["logical_bytes"] < f32["logical_bytes"]

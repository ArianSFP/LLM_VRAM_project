from __future__ import annotations

import unittest

from rankbounds_nvme.full_rank_down_check import _validated_compact_trace
from rankbounds_nvme.trace_v2 import QWEN_GEOMETRY, TraceValidation


class _TraceStub:
    def __init__(self, validation: TraceValidation) -> None:
        self.validation = validation
        self.calls: list[tuple[bool, bool]] = []

    def validate(
        self,
        *,
        require_complete_layers: bool,
        require_callback_equivalence: bool,
    ) -> TraceValidation:
        self.calls.append(
            (require_complete_layers, require_callback_equivalence)
        )
        return self.validation


def _valid_trace(**changes: object) -> TraceValidation:
    values: dict[str, object] = {
        "format": "rankbounds-qwen-trace-v2",
        "capture_mode": "compact",
        "shards": 1,
        "records": 40,
        "sequences": 1,
        "committed_tokens": 1,
        "layers": tuple(range(int(QWEN_GEOMETRY["layers"]))),
        "finite_fraction": 1.0,
    }
    values.update(changes)
    return TraceValidation(**values)


class FullRankTraceValidationTests(unittest.TestCase):
    def test_uses_raise_on_failure_validator_contract(self) -> None:
        trace = _TraceStub(_valid_trace())
        observed = _validated_compact_trace(trace)  # type: ignore[arg-type]
        self.assertEqual(observed, trace.validation)
        self.assertEqual(trace.calls, [(True, True)])

    def test_rejects_semantically_incomplete_validation_summary(self) -> None:
        for validation in (
            _valid_trace(capture_mode="calibration_full"),
            _valid_trace(layers=(0,)),
            _valid_trace(finite_fraction=0.99),
            _valid_trace(records=0),
        ):
            with self.subTest(validation=validation):
                with self.assertRaises(ValueError):
                    _validated_compact_trace(  # type: ignore[arg-type]
                        _TraceStub(validation)
                    )


if __name__ == "__main__":
    unittest.main()

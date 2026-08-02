"""One genuine down-projection full-rank correctness check.

This is deliberately a small soundness subset, not an efficacy estimator.  It
loads one selected expert from one authenticated compact-trace record, uses
the 512-column identity basis, and records reconstruction, containment,
rounded-value, fallback, and full-rank-tail checks.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from typing import Sequence

import numpy as np

from .bounds import assert_orthonormal, orthogonality_defect_upper
from .out_of_core import GroupKey, open_q8_projection_group
from .prepared_bounds import prepare_projection_grid
from .q8_store import Q8Store
from .rounding import same_target_bits
from .trace_v2 import (
    AUTHORITATIVE_MODEL_SHA256,
    QWEN_GEOMETRY,
    TraceDataset,
    TraceValidation,
    sha256_file,
)

BASIS_ORTHONORMALITY_TOLERANCE = 1e-12


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                allow_nan=False,
                indent=2,
                sort_keys=True,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validated_compact_trace(dataset: TraceDataset) -> TraceValidation:
    """Validate the trace using the v2 validator's raise-on-failure contract."""

    validation = dataset.validate(
        require_complete_layers=True,
        require_callback_equivalence=True,
    )
    expected_layers = tuple(range(int(QWEN_GEOMETRY["layers"])))
    if validation.format != "rankbounds-qwen-trace-v2":
        raise ValueError(
            f"full-rank check requires trace v2, got {validation.format!r}"
        )
    if validation.capture_mode != "compact":
        raise ValueError(
            "full-rank check requires a compact activation trace, got "
            f"{validation.capture_mode!r}"
        )
    if validation.layers != expected_layers:
        raise ValueError(
            "compact trace validation did not cover every declared layer"
        )
    if validation.finite_fraction != 1.0:
        raise ValueError("compact trace validation found nonfinite values")
    if validation.records <= 0 or validation.committed_tokens <= 0:
        raise ValueError("compact trace validation found no committed evidence")
    return validation


def run_check(
    *,
    model: Path,
    manifest: Path,
    output: Path,
    sequence_id: str,
    token_position: int,
    layer: int,
    selected_slot: int,
    codec: str,
    target_dtype: str,
) -> dict[str, object]:
    actual_model_sha = sha256_file(model)
    if actual_model_sha != AUTHORITATIVE_MODEL_SHA256:
        raise ValueError(
            f"authoritative model SHA-256 mismatch: {actual_model_sha}"
        )
    dataset = TraceDataset.open(
        manifest,
        expected_model_sha256=AUTHORITATIVE_MODEL_SHA256,
        expected_geometry=QWEN_GEOMETRY,
        allow_legacy_v1=False,
    )
    validation = _validated_compact_trace(dataset)
    chosen: tuple[dict[str, np.ndarray], int] | None = None
    for arrays in dataset.iter_shards():
        for row in range(len(arrays["layer"])):
            if (
                str(arrays["sequence_id"][row]) == sequence_id
                and int(arrays["token_position"][row]) == token_position
                and int(arrays["layer"][row]) == layer
            ):
                chosen = arrays, row
                break
        if chosen is not None:
            break
    if chosen is None:
        raise ValueError("requested compact-trace record was not found")
    arrays, row = chosen
    selected = np.asarray(arrays["selected_experts"][row], dtype=np.int64)
    if not 0 <= selected_slot < selected.size:
        raise ValueError("selected slot is outside the captured top-k")
    expert = int(selected[selected_slot])
    activation = np.asarray(
        arrays["x_down"][row, selected_slot], dtype=np.float64
    )

    store = Q8Store(model)
    key = GroupKey(layer, "down", expert)
    with open_q8_projection_group(store, key, codec=codec) as group:
        rank = group.input_size
        basis = np.eye(rank, dtype=np.float64)
        assert_orthonormal(
            basis, tolerance=BASIS_ORTHONORMALITY_TOLERANCE
        )
        basis_actual_gram_max_abs_defect = float(
            np.max(
                np.abs(
                    basis.T @ basis - np.eye(rank, dtype=np.float64)
                )
            )
        )
        prepared = prepare_projection_grid(
            group.base,
            group.residual,
            {"identity_full_rank": basis},
            ranks=(rank,),
            coefficient_precisions=(64,),
        )
        active = prepared.prepare_activation(
            activation, target=target_dtype
        )
        result = active.evaluate("identity_full_rank", rank, 64)
        reference = np.asarray(
            group.authoritative @ activation, dtype=np.float64
        )
        rounded_reference = np.asarray(reference, dtype=result.target)
        fallback = active.exact_residual_row_fallback(
            result, target=target_dtype
        )
        interval_failures = int(
            np.count_nonzero(
                (reference < result.seal.lower)
                | (reference > result.seal.upper)
            )
        )
        sealed_failures = int(
            np.count_nonzero(
                result.seal.sealed
                & ~same_target_bits(
                    result.seal.rounded,
                    rounded_reference,
                    result.target,
                )
            )
        )
        fallback_failures = int(
            np.count_nonzero(
                ~same_target_bits(
                    fallback, rounded_reference, result.target
                )
            )
        )
        exact_tail = group.residual - (group.residual @ basis) @ basis.T
        exact_tail_max = float(np.max(np.abs(exact_tail)))
        reconstruction_failures = int(
            np.count_nonzero(
                (group.base + group.residual) != group.authoritative
            )
        )
        soundness_failures = (
            interval_failures
            + sealed_failures
            + fallback_failures
            + reconstruction_failures
        )
        payload: dict[str, object] = {
            "schema": "rankbounds-genuine-full-rank-down-check-v1",
            "status": "pass" if soundness_failures == 0 else "fail",
            "evidence_grade": "genuine_activation_nvme_screening",
            "bound_grade": "mathematical_sound",
            "model_sha256": actual_model_sha,
            "trace_manifest_sha256": sha256_file(manifest),
            "trace_validation": asdict(validation),
            "sequence_id": sequence_id,
            "token_position": token_position,
            "layer": layer,
            "expert": expert,
            "selected_slot": selected_slot,
            "projection": "down",
            "codec": codec,
            "basis_method": "identity_full_rank",
            "rank": rank,
            "coefficient_precision": 64,
            "target_dtype": np.dtype(target_dtype).name,
            "rows": group.output_size,
            "rows_sealed": int(np.count_nonzero(result.seal.sealed)),
            "rows_unresolved": int(np.count_nonzero(result.unresolved)),
            "basis_orthonormality_validated": True,
            "basis_orthonormality_tolerance": (
                BASIS_ORTHONORMALITY_TOLERANCE
            ),
            "basis_actual_gram_max_abs_defect": (
                basis_actual_gram_max_abs_defect
            ),
            "basis_orthogonality_defect_upper": float(
                orthogonality_defect_upper(basis)
            ),
            "exact_materialized_tail_max_abs": exact_tail_max,
            "declared_conservative_tail_radius_max": float(
                np.max(result.tail_error)
            ),
            "full_rank_ideal_tail_zero": exact_tail_max == 0.0,
            "interval_failures": interval_failures,
            "sealed_value_failures": sealed_failures,
            "fallback_failures": fallback_failures,
            "reconstruction_failures": reconstruction_failures,
            "soundness_failures": soundness_failures,
            "w0_hash": result.w0_sha256,
            "residual_hash": result.residual_sha256,
            "activation_hash": result.activation_sha256,
        }
    _atomic_json(output, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one genuine 512-direction down full-rank check"
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sequence-id", default="technical_test_01")
    parser.add_argument("--token-position", type=int, default=0)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--selected-slot", type=int, default=0)
    parser.add_argument("--codec", default="high2_centered")
    parser.add_argument(
        "--target-dtype", choices=("float16", "float32"), default="float32"
    )
    args = parser.parse_args(argv)
    result = run_check(
        model=args.model,
        manifest=args.manifest,
        output=args.output,
        sequence_id=args.sequence_id,
        token_position=args.token_position,
        layer=args.layer,
        selected_slot=args.selected_slot,
        codec=args.codec,
        target_dtype=args.target_dtype,
    )
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result["soundness_failures"] == 0 else 2


if __name__ == "__main__":  # pragma: no cover - CLI wrapper.
    raise SystemExit(main())


__all__ = ["main", "run_check"]

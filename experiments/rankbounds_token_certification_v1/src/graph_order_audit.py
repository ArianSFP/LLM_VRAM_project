"""Bitwise audit of captured final-MoE aggregation and residual-add ordering.

This is genuine-backend equivalence evidence (grade D), not an analytical
uncertainty bound and therefore never authorizes a token certificate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from rankbounds_nvme.raw_capture import _raw_array, load_raw_capture
from rankbounds_nvme.trace_v2 import AUTHORITATIVE_MODEL_SHA256


@dataclass(frozen=True)
class GraphOrderRow:
    sequence_id: str
    token_position: int
    operation: str
    elements: int
    mismatch_count: int
    max_abs_error: float
    bitwise_equal: bool


def _named_records(directory: Path) -> dict[tuple[int, str], np.ndarray]:
    raw = load_raw_capture(
        directory,
        require_tool_hash_verification=True,
        expected_model_sha256=AUTHORITATIVE_MODEL_SHA256,
    )
    result: dict[tuple[int, str], np.ndarray] = {}
    wanted = {
        "attn_residual-39",
        "ffn_moe_down-39",
        "ffn_moe_weighted-39",
        "ffn_moe_out-39",
        "ffn_moe_weights_norm-39",
        "ffn_shexp_gated-39",
        "ffn_out-39",
        "l_out-39",
    }
    for record in raw.records:
        name = str(record.metadata.get("name", ""))
        if name not in wanted:
            continue
        key = (record.token_position, name)
        if key in result:
            raise ValueError(f"duplicate captured tensor {key}")
        value = _raw_array(record)
        if value.dtype != np.dtype("<f4"):
            raise ValueError(f"{name} is not lossless captured F32")
        result[key] = np.ascontiguousarray(value)
    return result


def _compare(
    sequence_id: str,
    token_position: int,
    operation: str,
    computed: np.ndarray,
    captured: np.ndarray,
) -> GraphOrderRow:
    left = np.asarray(computed, dtype="<f4")
    right = np.asarray(captured, dtype="<f4")
    if left.shape != right.shape:
        raise ValueError(
            f"{operation} shape mismatch: {left.shape} != {right.shape}"
        )
    mismatches = left.view("<u4") != right.view("<u4")
    absolute = np.abs(left.astype(np.float64) - right.astype(np.float64))
    return GraphOrderRow(
        sequence_id=sequence_id,
        token_position=token_position,
        operation=operation,
        elements=left.size,
        mismatch_count=int(np.count_nonzero(mismatches)),
        max_abs_error=float(np.max(absolute, initial=0.0)),
        bitwise_equal=not bool(np.any(mismatches)),
    )


def audit_directory(directory: str | Path) -> tuple[GraphOrderRow, ...]:
    root = Path(directory).resolve()
    arrays = _named_records(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    sequence_id = str(manifest["sequence_id"])
    positions = sorted({token for token, _name in arrays})
    expected_names = {
        "attn_residual-39",
        "ffn_moe_down-39",
        "ffn_moe_weighted-39",
        "ffn_moe_out-39",
        "ffn_moe_weights_norm-39",
        "ffn_shexp_gated-39",
        "ffn_out-39",
        "l_out-39",
    }
    rows: list[GraphOrderRow] = []
    for token in positions:
        missing = {
            name for name in expected_names if (token, name) not in arrays
        }
        if missing:
            raise ValueError(f"token {token} misses {sorted(missing)}")
        down = arrays[(token, "ffn_moe_down-39")].T
        weights = arrays[(token, "ffn_moe_weights_norm-39")]
        captured_weighted = arrays[(token, "ffn_moe_weighted-39")].T
        weighted = np.multiply(
            down, weights[:, np.newaxis], dtype=np.float32
        )
        rows.append(
            _compare(
                sequence_id,
                token,
                "per_slot_f32_routing_multiply",
                weighted,
                captured_weighted,
            )
        )
        aggregate = weighted[0].copy()
        for slot in range(1, weighted.shape[0]):
            aggregate = np.add(
                aggregate, weighted[slot], dtype=np.float32
            )
        captured_aggregate = arrays[(token, "ffn_moe_out-39")]
        rows.append(
            _compare(
                sequence_id,
                token,
                "slot_0_through_7_sequential_f32_add",
                aggregate,
                captured_aggregate,
            )
        )
        shared = arrays[(token, "ffn_shexp_gated-39")]
        ffn_out = np.add(aggregate, shared, dtype=np.float32)
        captured_ffn_out = arrays[(token, "ffn_out-39")]
        rows.append(
            _compare(
                sequence_id,
                token,
                "routed_plus_shared_f32_add",
                ffn_out,
                captured_ffn_out,
            )
        )
        residual = arrays[(token, "attn_residual-39")]
        l_out = np.add(ffn_out, residual, dtype=np.float32)
        rows.append(
            _compare(
                sequence_id,
                token,
                "ffn_plus_residual_f32_add",
                l_out,
                arrays[(token, "l_out-39")],
            )
        )
    return tuple(rows)


def _write_csv(path: Path, rows: Iterable[GraphOrderRow]) -> None:
    materialized = [asdict(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(GraphOrderRow.__dataclass_fields__)
        )
        writer.writeheader()
        writer.writerows(materialized)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    rows = tuple(
        row for trace in args.traces for row in audit_directory(trace)
    )
    _write_csv(args.output, rows)
    summary = {
        "schema": "rankbounds-token-certification-graph-order-audit-v1",
        "evidence_grade": "empirical_capture_backend_certificate",
        "certificate_claim": False,
        "trace_directories": len(args.traces),
        "token_positions": len(
            {(row.sequence_id, row.token_position) for row in rows}
        ),
        "comparisons": len(rows),
        "mismatch_comparisons": sum(not row.bitwise_equal for row in rows),
        "mismatch_elements": sum(row.mismatch_count for row in rows),
        "status": (
            "pass" if rows and all(row.bitwise_equal for row in rows)
            else "fail"
        ),
        "scope": (
            "captured final-MoE multiply/aggregate/shared/residual graph order; "
            "empirical equality only"
        ),
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

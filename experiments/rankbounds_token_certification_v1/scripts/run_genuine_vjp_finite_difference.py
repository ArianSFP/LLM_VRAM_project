"""Validate the continuous final-head margin VJP on genuine activations."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from token_certification.final_down import (  # noqa: E402
    validate_rmsnorm_margin_vjp,
)
from token_certification.intervals import greedy_argmax  # noqa: E402
from token_certification.model_io import (  # noqa: E402
    ModelFinalHead,
    require_verified_model,
)
from token_certification.traces import load_raw_final_layer  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _unit(value: np.ndarray) -> np.ndarray | None:
    vector = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    return None if norm == 0.0 else vector / norm


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=float, default=1e-4)
    args = parser.parse_args()
    require_verified_model(args.model, args.verification)
    records = load_raw_final_layer(args.trace)
    rows: list[dict[str, object]] = []
    with ModelFinalHead.open(args.model) as model:
        for record in records:
            if record.final_residual_exact is None or record.exact_logits is None:
                raise ValueError("genuine VJP validation needs final state/logits")
            exact = np.asarray(record.exact_logits, dtype=np.float64)
            candidate = greedy_argmax(exact)
            ids = np.arange(exact.size, dtype=np.int64)
            order = np.lexsort((ids, -exact))
            competitor = int(next(token for token in order if token != candidate))
            difference = (
                model.unembedding.rows(candidate, candidate + 1)[0]
                - model.unembedding.rows(competitor, competitor + 1)[0]
            )
            hidden = np.asarray(record.final_residual_exact, dtype=np.float64)
            directions: list[tuple[str, np.ndarray]] = []
            hidden_direction = _unit(hidden)
            if hidden_direction is not None:
                directions.append(("unit_final_residual", hidden_direction))
            if record.exact_routed_aggregate is not None:
                routed_direction = _unit(record.exact_routed_aggregate)
                if routed_direction is not None:
                    directions.append(
                        ("unit_final_routed_aggregate", routed_direction)
                    )
            seed = 20260730 + 1009 * record.token_position
            random_direction = _unit(
                np.random.default_rng(seed).normal(size=hidden.size)
            )
            assert random_direction is not None
            directions.append(("deterministic_unit_random", random_direction))
            for direction_name, direction in directions:
                result = validate_rmsnorm_margin_vjp(
                    hidden,
                    model.output_norm,
                    difference,
                    direction,
                    model.epsilon,
                    step=args.step,
                )
                rows.append(
                    {
                        "sequence_id": record.sequence_id,
                        "token_position": record.token_position,
                        "candidate_token": candidate,
                        "competitor_token": competitor,
                        "exact_backend_top1_top2_margin": float(
                            exact[candidate] - exact[competitor]
                        ),
                        "direction": direction_name,
                        **asdict(result),
                        "vjp_target_contract": (
                            "continuous_float64_rmsnorm_plus_"
                            "dequantized_q8_real_unembedding_surrogate"
                        ),
                        "authoritative_backend_vjp": False,
                        "operation_order": (
                            "float64 dot(h,h), divide width, add epsilon, "
                            "sqrt, gamma*h/denominator, dequantized-Q8 real dot"
                        ),
                        "dtype_assumptions": (
                            "stored captured F32 hidden promoted to float64; "
                            "F32 norm weights and Q8 rows exactly dequantized "
                            "to float64"
                        ),
                        "evidence_grade": "nominal_vjp_oracle",
                        "certificate_claim": False,
                        "trace_manifest_sha256": (
                            record.trace_manifest_sha256
                        ),
                    }
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "schema": "rankbounds-token-certification-genuine-vjp-fd-v1",
        "status": "pass",
        "evidence_grade": "nominal_vjp_oracle",
        "certificate_claim": False,
        "sequence_count": len({row["sequence_id"] for row in rows}),
        "token_count": len(
            {
                (row["sequence_id"], row["token_position"])
                for row in rows
            }
        ),
        "comparisons": len(rows),
        "maximum_absolute_error": max(
            float(row["absolute_error"]) for row in rows
        ),
        "maximum_relative_error": max(
            float(row["relative_error"]) for row in rows
        ),
        "vjp_target_contract": rows[0]["vjp_target_contract"],
        "authoritative_backend_vjp": False,
        "trace_manifest_sha256": rows[0]["trace_manifest_sha256"],
        "output_csv_sha256": _sha256(args.output),
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage-gated genuine adjoint capture contract.

This module deliberately does not manufacture adjoints from the final-layer
forward-only corpus.  It provides the authenticated container used by a later
backend capture and emits an explicit blocker until the Stage-C geometry gate
and the required per-layer traces exist.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np


FORBIDDEN_FIELDS = {
    "target_token",
    "target_logits",
    "full_hidden",
    "correction_hidden",
    "exact_hidden_correction",
}


@dataclass(frozen=True)
class AdjointSample:
    sequence: str
    token_position: int
    layer: int
    projection: str
    candidate: int
    competitor: int
    adjoint: np.ndarray
    trace_sha256: str

    def validate(self) -> None:
        value = np.asarray(self.adjoint, dtype=np.float64)
        if value.ndim != 1 or not value.size or not np.all(np.isfinite(value)):
            raise ValueError("adjoint must be a finite nonempty vector")
        if self.layer < 0 or self.layer >= 40:
            raise ValueError("layer is outside the authenticated model")
        if self.projection not in {"gate", "up", "down"}:
            raise ValueError("unknown projection")
        if len(self.trace_sha256) != 64:
            raise ValueError("trace SHA-256 is malformed")


def reject_forbidden_fields(payload: object, prefix: str = "") -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            name = str(key).lower()
            path = f"{prefix}.{name}" if prefix else name
            if name in FORBIDDEN_FIELDS or "full_hidden - base_hidden" in name:
                raise ValueError(f"forbidden adjoint-training input: {path}")
            reject_forbidden_fields(value, path)
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            reject_forbidden_fields(value, f"{prefix}[{index}]")


def sample_digest(samples: Iterable[AdjointSample]) -> str:
    digest = hashlib.sha256()
    for sample in sorted(
        samples,
        key=lambda row: (
            row.sequence,
            row.token_position,
            row.layer,
            row.projection,
            row.candidate,
            row.competitor,
        ),
    ):
        sample.validate()
        header = (
            f"{sample.sequence}\0{sample.token_position}\0{sample.layer}\0"
            f"{sample.projection}\0{sample.candidate}\0{sample.competitor}\0"
            f"{sample.trace_sha256}\0"
        ).encode("utf-8")
        digest.update(header)
        digest.update(np.ascontiguousarray(sample.adjoint, dtype="<f8").tobytes())
    return digest.hexdigest()


def emit_blocked(work: Path) -> dict[str, object]:
    capability = json.loads(
        (work / "runs" / "trace_capability_audit" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    run = work / "runs" / "adjoint_capture"
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run / name).mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "schema": "rankbounds-multilayer-adjoint-capture-v1",
        "status": "blocked_by_stage_gate_and_missing_multilayer_traces",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "genuine_samples_captured": "unavailable_not_executed",
        "captured_operator_layers": capability.get("captured_operator_layers"),
        "required_missing_layers": list(range(39)),
        "test_opened": False,
        "blocker": (
            "Stage C was not authorized and the authenticated corpus contains no "
            "layers 0-38 forward states or downstream adjoints"
        ),
    }
    (run / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run / "resolved_config.json").write_text(
        (work / "config" / "adjoint_bases.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (run / "provenance.json").write_text(
        json.dumps(
            {
                "trace_capability_summary_sha256": hashlib.sha256(
                    (work / "runs" / "trace_capability_audit" / "summary.json").read_bytes()
                ).hexdigest(),
                "test_payload_opened": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (run / "STATUS.md").write_text(
        "# Status\n\nBlocked by the Stage-C gate and absent layers 0-38 traces.\n",
        encoding="utf-8",
    )
    (run / "REPORT.md").write_text(
        "# Adjoint capture\n\nNo genuine adjoint sample was captured. The stage is "
        "fail-closed; no nominal VJP was substituted.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(emit_blocked(args.work_dir.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline activation-codebook reference and conditional-stage gate.

Nearest-codeword selection is only a proposal.  The sound interval is derived
from the exact codeword residual and an upward-contained row norm.  None of
the NumPy arithmetic here belongs to the proposed GPU-only deployment path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from .common import WORK_DIR
    from .stage_status import write_unavailable_run
except ImportError:
    from common import WORK_DIR  # type: ignore
    from stage_status import write_unavailable_run  # type: ignore


def nearest_codeword_proposals(vectors: np.ndarray, codewords: np.ndarray) -> np.ndarray:
    """Return deterministic nearest-codeword indices without claiming proof."""

    values = np.asarray(vectors, dtype=np.float64)
    centres = np.asarray(codewords, dtype=np.float64)
    if values.ndim != 2 or centres.ndim != 2 or values.shape[1] != centres.shape[1]:
        raise ValueError("vectors and codewords must be rank-2 with equal width")
    distances = np.sum((values[:, None, :] - centres[None, :, :]) ** 2, axis=2)
    return np.argmin(distances, axis=1).astype(np.int64)


def certified_lookup_interval(
    *,
    vector: np.ndarray,
    codeword: np.ndarray,
    signed_lookup: float,
    row_norm_upward: float,
) -> tuple[float, float]:
    """Bound ``row @ vector`` around an authenticated codeword lookup."""

    value = np.asarray(vector, dtype=np.float64)
    centre = np.asarray(codeword, dtype=np.float64)
    if value.shape != centre.shape or value.ndim != 1:
        raise ValueError("vector and codeword must be equal-width vectors")
    if not np.isfinite(signed_lookup) or not np.isfinite(row_norm_upward):
        raise ValueError("lookup and norm must be finite")
    if row_norm_upward < 0:
        raise ValueError("upward row norm must be nonnegative")
    residual_norm = float(np.linalg.norm(value - centre))
    radius = float(row_norm_upward) * residual_norm
    lower = float(np.nextafter(np.float64(signed_lookup - radius), -np.inf))
    upper = float(np.nextafter(np.float64(signed_lookup + radius), np.inf))
    return lower, upper


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="activation-codebooks-not-run-20260802-01")
    args = parser.parse_args(argv)
    config_path = WORK_DIR / "config" / "codebooks.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("enabled") is not True:
        reason = (
            "conditional_codebook_stage_not_authorized; signed_refinement_return_and_"
            "row_streaming_cost_preconditions_not_established"
        )
        run_dir = write_unavailable_run(
            category="activation_codebooks",
            run_id=args.run_id,
            stage="OPTIONAL_ACTIVATION_CODEBOOKS",
            reason=reason,
        )
        print(json.dumps({"status": "UNAVAILABLE_NOT_RUN", "run_dir": str(run_dir)}, indent=2))
        return 2
    raise RuntimeError(
        "codebooks.json was enabled without frozen training traces and an operating point"
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Genuine train/validation geometry screens for the affine-certificate study.

This executable is deliberately fail-closed about the data split: it knows
only the ``*_train_*`` and ``*_val_*`` capture names and rejects any request
to use a test split.  The authoritative GGUF and source traces are opened
read-only through the source experiment APIs.  Generated caches and results
are written below the new affine experiment only.

The screens in this file are evidence grade B/B2.  They operate on the
documented continuous RMSNorm/dequantized-Q8-real-head VJP surrogate; no row
produced here is a Grade-C token certificate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np


SOURCE_COMMIT = "330917c6e998a821d75c1943feef735595e513a5"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
RANKS = (0, 2, 4, 8, 16, 32, 64)
BLOCK_WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128, 512)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
RANDOM_SEED = 7302026

_SAFE_VECTOR_NORM: Any | None = None
_SAFE_ROW_NORM: Any | None = None
_SAFE_SUM_REDUCTION: Any | None = None
_SAFE_SUM: Any | None = None
_SAFE_PRODUCT: Any | None = None
_SAFE_FROBENIUS: Any | None = None


def _configure_safe_bounds(source_dir: Path, work_dir: Path) -> None:
    """Bind tested outward helpers before any genuine bound is evaluated."""

    global _SAFE_VECTOR_NORM, _SAFE_ROW_NORM, _SAFE_SUM_REDUCTION
    global _SAFE_SUM, _SAFE_PRODUCT, _SAFE_FROBENIUS
    sys.path.insert(0, str(source_dir / "src"))
    sys.path.insert(0, str(work_dir / "src"))
    from rankbounds_nvme.bounds import (  # type: ignore
        _nonnegative_reduction_upper,
        nonnegative_product_upper,
        nonnegative_sum_upper,
        row_norm_upper,
        vector_norm_upper,
    )
    from affine_core import frobenius_norm_upper  # type: ignore

    _SAFE_VECTOR_NORM = vector_norm_upper
    _SAFE_ROW_NORM = row_norm_upper
    _SAFE_SUM_REDUCTION = _nonnegative_reduction_upper
    _SAFE_SUM = nonnegative_sum_upper
    _SAFE_PRODUCT = nonnegative_product_upper
    _SAFE_FROBENIUS = frobenius_norm_upper


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields: list[str] = []
    seen: set[str] = set()
    for row in materialized:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _up(value: float) -> float:
    if not math.isfinite(value):
        return value
    return float(np.nextafter(np.float64(value), np.float64(np.inf)))


def _l2(value: np.ndarray) -> float:
    if _SAFE_VECTOR_NORM is None:
        raise RuntimeError("safe outward bound helpers are not configured")
    return float(_SAFE_VECTOR_NORM(np.asarray(value, dtype=np.float64)))


def _sum_up(values: Iterable[float]) -> float:
    if _SAFE_SUM_REDUCTION is None:
        raise RuntimeError("safe outward bound helpers are not configured")
    array = np.fromiter((float(value) for value in values), dtype=np.float64)
    if not array.size:
        return 0.0
    return float(_SAFE_SUM_REDUCTION(array, axis=0))


def _product_up(left: float, right: float) -> float:
    if _SAFE_PRODUCT is None:
        raise RuntimeError("safe outward bound helpers are not configured")
    return float(_SAFE_PRODUCT(float(left), float(right)))


def _quantiles(values: Sequence[float]) -> dict[str, float | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {name: None for name in ("mean", "p10", "p50", "p90", "p99", "max")}
    q = np.quantile(array, (0.10, 0.50, 0.90, 0.99))
    return {
        "mean": float(np.mean(array)),
        "p10": float(q[0]),
        "p50": float(q[1]),
        "p90": float(q[2]),
        "p99": float(q[3]),
        "max": float(np.max(array)),
    }


def _peak_rss_bytes() -> int | None:
    try:
        import psutil  # type: ignore

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def _source_imports(source_dir: Path) -> dict[str, Any]:
    source_python = source_dir / "src"
    if not source_python.is_dir():
        raise FileNotFoundError(source_python)
    sys.path.insert(0, str(source_python))
    from token_certification.final_down import rmsnorm_vjp  # type: ignore
    from token_certification.intervals import greedy_argmax, rmsnorm  # type: ignore
    from token_certification.model_io import ModelFinalHead  # type: ignore
    from token_certification.traces import load_raw_final_layer  # type: ignore

    return {
        "ModelFinalHead": ModelFinalHead,
        "greedy_argmax": greedy_argmax,
        "load_raw_final_layer": load_raw_final_layer,
        "rmsnorm": rmsnorm,
        "rmsnorm_vjp": rmsnorm_vjp,
    }


def _trace_paths(trace_root: Path, split: str) -> list[Path]:
    if split not in {"train", "validation"}:
        raise ValueError("genuine screens may open train/validation only; test is forbidden")
    marker = "_train_01__offset_000" if split == "train" else "_val_01__offset_000"
    paths = sorted(path for path in trace_root.iterdir() if path.is_dir() and marker in path.name)
    expected = 8 if split == "train" else 4
    if len(paths) != expected:
        raise ValueError(f"{split} trace directory count {len(paths)} != {expected}")
    if any("_test_" in path.name for path in paths):
        raise RuntimeError("test trace selected by a train/validation screen")
    return paths


def _load_records(loader: Any, paths: Iterable[Path]) -> list[Any]:
    records: list[Any] = []
    keys: set[tuple[str, int]] = set()
    for path in paths:
        if "_test_" in path.name:
            raise RuntimeError(f"test trace access is forbidden: {path}")
        for record in loader(path):
            key = (str(record.sequence_id), int(record.token_position))
            if key in keys:
                raise ValueError(f"duplicate trace record {key}")
            if not record.level3_available:
                raise ValueError(f"Level-3 data unavailable for {key}")
            keys.add(key)
            records.append(record)
    return records


def _top_competitors(logits: np.ndarray, candidate: int, count: int = 2) -> list[int]:
    ids = np.arange(logits.size, dtype=np.int64)
    order = np.lexsort((ids, -np.asarray(logits, dtype=np.float64)))
    return [int(token) for token in order if int(token) != candidate][:count]


def _load_source_nominal(path: Path) -> tuple[
    dict[tuple[str, int], tuple[int, tuple[int, ...]]],
    dict[tuple[str, int, int, int, int], dict[str, str]],
]:
    token_map: dict[tuple[str, int], tuple[int, tuple[int, ...]]] = {}
    rows_by_key: dict[tuple[str, int, int, int, int], dict[str, str]] = {}
    token_rows: dict[tuple[str, int], list[dict[str, str]]] = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (
                row["sequence_id"],
                int(row["token_position"]),
                int(row["rank"]),
                int(row["candidate_token"]),
                int(row["competitor_token"]),
            )
            if key in rows_by_key:
                raise ValueError(f"duplicate source nominal row {key}")
            rows_by_key[key] = row
            token_rows.setdefault((key[0], key[1]), []).append(row)
    for token_key, rows in token_rows.items():
        candidates = {int(row["candidate_token"]) for row in rows}
        ranks = {int(row["rank"]) for row in rows}
        if len(candidates) != 1 or ranks != set(RANKS):
            raise ValueError(f"invalid source top-two rows for {token_key}")
        if any(sum(int(row["rank"]) == rank for row in rows) != 2 for rank in RANKS):
            raise ValueError(f"source nominal rank does not contain two competitors: {token_key}")
        # Competitors may change as the progressive shadow changes.  Preserve
        # their first source-file occurrence and carry an explicit active-rank
        # mask in each PairMetadata row below.
        competitors = tuple(
            dict.fromkeys(int(row["competitor_token"]) for row in rows)
        )
        token_map[token_key] = (
            next(iter(candidates)),
            competitors,
        )
    return token_map, rows_by_key


@dataclass(frozen=True)
class PairMetadata:
    pair_index: int
    split: str
    sequence_id: str
    token_position: int
    prompt_domain: str
    candidate: int
    competitor: int
    exact_continuous_margin: float
    exact_authoritative_margin: float
    trace_sha: str
    active_ranks: tuple[int, ...]


@dataclass(frozen=True)
class OccurrenceMetadata:
    occurrence_index: int
    pair_index: int
    split: str
    sequence_id: str
    token_position: int
    slot: int
    expert: int
    routing_weight: float


def _cache_paths(work: Path) -> tuple[Path, Path]:
    return (
        work / "artifacts" / "genuine_train_validation_geometry.npz",
        work / "artifacts" / "genuine_train_validation_geometry.json",
    )


def prepare_cache(work: Path, source: Path, model_path: Path, *, force: bool = False) -> dict[str, Any]:
    """Extract genuine x, a and R.T@a arrays, streaming one expert at a time."""

    array_path, metadata_path = _cache_paths(work)
    if array_path.exists() and metadata_path.exists() and not force:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("model_sha") != MODEL_SHA or metadata.get("test_opened") is not False:
            raise RuntimeError("existing genuine cache provenance is invalid")
        return metadata

    api = _source_imports(source)
    trace_root = source / "traces" / "pilot_128_q8_contract_20260730"
    nominal_path = (
        source
        / "runs"
        / "nominal_validation_top2_corrected_ranks0_64_20260730"
        / "tables"
        / "nominal_vjp_oracle.csv"
    )
    for required in (trace_root, nominal_path, model_path):
        if not required.exists():
            raise FileNotFoundError(required)
    validation_tokens, source_nominal = _load_source_nominal(nominal_path)
    train_records = _load_records(api["load_raw_final_layer"], _trace_paths(trace_root, "train"))
    validation_records = _load_records(
        api["load_raw_final_layer"], _trace_paths(trace_root, "validation")
    )
    if len(train_records) != 64 or len(validation_records) != 32:
        raise ValueError("expected 64 train and 32 validation committed positions")
    train_sequences = {str(record.sequence_id) for record in train_records}
    validation_sequences = {str(record.sequence_id) for record in validation_records}
    if train_sequences & validation_sequences:
        raise RuntimeError("whole-sequence split overlap")

    pairs: list[PairMetadata] = []
    occurrences: list[OccurrenceMetadata] = []
    x_values: list[np.ndarray] = []
    a_values: list[np.ndarray] = []
    pair_vjps: list[np.ndarray] = []
    pair_vjp_indices: list[int] = []
    source_shadow: dict[str, float] = {}
    started = time.perf_counter()
    peak = _peak_rss_bytes()

    with api["ModelFinalHead"].open(model_path) as model:
        for split, records in (("train", train_records), ("validation", validation_records)):
            for trace in records:
                exact_logits = np.asarray(trace.exact_logits, dtype=np.float64)
                exact_candidate = int(api["greedy_argmax"](exact_logits))
                token_key = (str(trace.sequence_id), int(trace.token_position))
                if split == "validation":
                    if token_key not in validation_tokens:
                        raise ValueError(f"validation token absent from source nominal run: {token_key}")
                    candidate, competitors = validation_tokens[token_key]
                    if candidate != exact_candidate:
                        raise RuntimeError(f"source candidate disagrees with target for {token_key}")
                else:
                    candidate = exact_candidate
                    competitors = tuple(_top_competitors(exact_logits, candidate, 2))
                candidate_row = model.unembedding.rows(candidate, candidate + 1)[0]
                exact_hidden = np.asarray(trace.final_residual_exact, dtype=np.float64)
                exact_norm = api["rmsnorm"](exact_hidden, model.output_norm, model.epsilon)
                for competitor in competitors:
                    competitor_row = model.unembedding.rows(competitor, competitor + 1)[0]
                    direction = np.asarray(candidate_row - competitor_row, dtype=np.float64)
                    hidden_vjp = np.asarray(
                        api["rmsnorm_vjp"](
                            exact_hidden, model.output_norm, direction, model.epsilon
                        ),
                        dtype=np.float64,
                    )
                    vjp_index = len(pair_vjps)
                    pair_vjps.append(hidden_vjp)
                    pair_index = len(pairs)
                    pair_vjp_indices.append(vjp_index)
                    pairs.append(
                        PairMetadata(
                            pair_index=pair_index,
                            split=split,
                            sequence_id=str(trace.sequence_id),
                            token_position=int(trace.token_position),
                            prompt_domain=str(trace.prompt_domain),
                            candidate=candidate,
                            competitor=int(competitor),
                            exact_continuous_margin=float(direction @ exact_norm),
                            exact_authoritative_margin=float(
                                exact_logits[candidate] - exact_logits[competitor]
                            ),
                            trace_sha=str(trace.trace_manifest_sha256),
                            active_ranks=(
                                tuple(
                                    rank
                                    for rank in RANKS
                                    if (
                                        str(trace.sequence_id),
                                        int(trace.token_position),
                                        rank,
                                        candidate,
                                        int(competitor),
                                    )
                                    in source_nominal
                                )
                                if split == "validation"
                                else tuple(RANKS)
                            ),
                        )
                    )
                    if split == "validation":
                        for rank in RANKS:
                            nominal_key = (
                                str(trace.sequence_id),
                                int(trace.token_position),
                                rank,
                                candidate,
                                int(competitor),
                            )
                            source_row = source_nominal.get(nominal_key)
                            if source_row is not None:
                                source_shadow["|".join(map(str, nominal_key))] = float(
                                    source_row["shadow_margin"]
                                )
                    for slot, expert_raw in enumerate(trace.selected_experts):
                        expert = int(expert_raw)
                        weight = float(np.float32(trace.routing_weights[slot]))
                        occurrence_index = len(occurrences)
                        occurrences.append(
                            OccurrenceMetadata(
                                occurrence_index=occurrence_index,
                                pair_index=pair_index,
                                split=split,
                                sequence_id=str(trace.sequence_id),
                                token_position=int(trace.token_position),
                                slot=slot,
                                expert=expert,
                                routing_weight=weight,
                            )
                        )
                        x_values.append(np.asarray(trace.x_down[slot], dtype=np.float64))
                        a_values.append(weight * hidden_vjp)

        x = np.ascontiguousarray(np.vstack(x_values), dtype=np.float64)
        a = np.ascontiguousarray(np.vstack(a_values), dtype=np.float64)
        dual = np.empty((len(occurrences), 512), dtype=np.float64)
        exact_scalar = np.empty(len(occurrences), dtype=np.float64)
        by_expert: dict[int, list[int]] = {}
        for occurrence in occurrences:
            by_expert.setdefault(occurrence.expert, []).append(occurrence.occurrence_index)
        train_experts = {
            occurrence.expert for occurrence in occurrences if occurrence.split == "train"
        }
        residual_covariance = np.zeros((512, 512), dtype=np.float64)
        residual_compensation = np.zeros_like(residual_covariance)
        checkpoint_dir = work / "runs" / "basis_screen" / "checkpoints" / "geometry_extract"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for expert_number, expert in enumerate(sorted(by_expert), 1):
            expert_started = time.perf_counter()
            _base, residual = model.experts.base_and_residual(
                39, expert, "down", "high2_centered"
            )
            indices = np.asarray(by_expert[expert], dtype=np.int64)
            # A @ R computes all R.T @ a vectors for this expert in one BLAS call.
            dual[indices] = a[indices] @ residual
            exact_scalar[indices] = np.einsum(
                "ij,ij->i", dual[indices], x[indices], dtype=np.float64
            )
            if expert in train_experts:
                gram = residual.T @ residual
                adjusted = gram - residual_compensation
                updated = residual_covariance + adjusted
                residual_compensation[...] = (updated - residual_covariance) - adjusted
                residual_covariance[...] = updated
            peak_now = _peak_rss_bytes()
            if peak_now is not None:
                peak = max(peak or 0, peak_now)
            write_json(
                checkpoint_dir / f"expert_{expert:03d}.json",
                {
                    "expert": expert,
                    "ordinal": expert_number,
                    "expert_total": len(by_expert),
                    "occurrences": len(indices),
                    "included_in_train_residual_covariance": expert in train_experts,
                    "elapsed_seconds": time.perf_counter() - expert_started,
                },
            )

    array_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = array_path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        x=x,
        a=a,
        dual=dual,
        exact_scalar=exact_scalar,
        pair_vjp=np.ascontiguousarray(np.vstack(pair_vjps), dtype=np.float64),
        pair_vjp_index=np.asarray(pair_vjp_indices, dtype=np.int64),
        residual_covariance=residual_covariance,
    )
    os.replace(temporary, array_path)
    metadata = {
        "schema": "genuine_train_validation_geometry_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "source_dir": str(source),
        "model_path": str(model_path),
        "trace_root": str(trace_root),
        "source_nominal_path": str(nominal_path),
        "source_nominal_sha256": sha256_file(nominal_path),
        "array_path": str(array_path),
        "array_sha256": sha256_file(array_path),
        "pairs": [asdict(pair) for pair in pairs],
        "occurrences": [asdict(occurrence) for occurrence in occurrences],
        "source_shadow_margin": source_shadow,
        "train_sequences": sorted(train_sequences),
        "validation_sequences": sorted(validation_sequences),
        "train_tokens": len(train_records),
        "validation_tokens": len(validation_records),
        "train_pairs": sum(pair.split == "train" for pair in pairs),
        "validation_pairs": sum(pair.split == "validation" for pair in pairs),
        "train_observed_experts": sorted(train_experts),
        "all_observed_experts": sorted(by_expert),
        "test_opened": False,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_rss_bytes": peak,
    }
    write_json(metadata_path, metadata)
    return metadata


def load_cache(work: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    array_path, metadata_path = _cache_paths(work)
    if not array_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("genuine cache is absent; run the basis stage first")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("test_opened") is not False:
        raise RuntimeError("cache split provenance is not fail-closed")
    if sha256_file(array_path) != metadata["array_sha256"]:
        raise RuntimeError("genuine cache hash mismatch")
    archive = np.load(array_path, allow_pickle=False)
    arrays = {name: archive[name] for name in archive.files}
    archive.close()
    return metadata, arrays


def _common(
    *,
    run_id: str,
    split: str,
    pair: dict[str, Any] | None,
    method: str,
    evidence_grade: str,
    basis_method: str = "",
    right_rank: int = 0,
    output_rank: int = 0,
    block_size: int = 512,
    generator_count: int = 0,
    coefficient_precision: str = "exact_float64",
    expert: int | str = "",
    status: str = "offline_geometry_oracle",
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": "" if pair is None else pair["trace_sha"],
        "split": split,
        "sequence": "" if pair is None else pair["sequence_id"],
        "token_position": "" if pair is None else pair["token_position"],
        "evidence_grade": evidence_grade,
        "candidate": "" if pair is None else pair["candidate"],
        "competitor": "" if pair is None else pair["competitor"],
        "expert": expert,
        "basis_method": basis_method,
        "right_rank": right_rank,
        "output_rank": output_rank,
        "block_size": block_size,
        "generator_count": generator_count,
        "coefficient_precision": coefficient_precision,
        "method": method,
        "oracle_deployable_status": status,
    }


def _basis_module(work: Path) -> Any:
    sys.path.insert(0, str(work / "src"))
    import basis_methods  # type: ignore

    return basis_methods


def _basis_bundle_paths(work: Path) -> tuple[Path, Path]:
    return (
        work / "runs" / "basis_screen" / "checkpoints" / "basis_bundle.npz",
        work / "runs" / "basis_screen" / "checkpoints" / "basis_bundle.json",
    )


def _pair_occurrence_map(metadata: dict[str, Any]) -> dict[int, list[int]]:
    result: dict[int, list[int]] = {}
    for occurrence in metadata["occurrences"]:
        result.setdefault(int(occurrence["pair_index"]), []).append(
            int(occurrence["occurrence_index"])
        )
    return result


def _build_basis_results(
    work: Path, metadata: dict[str, Any], arrays: dict[str, np.ndarray]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    methods = _basis_module(work)
    occurrences = metadata["occurrences"]
    train_indices = np.asarray(
        [row["occurrence_index"] for row in occurrences if row["split"] == "train"],
        dtype=np.int64,
    )
    # Activation samples are unique per token/slot, not duplicated by competitor.
    unique_x_indices: list[int] = []
    seen_x: set[tuple[str, int, int]] = set()
    for row in occurrences:
        if row["split"] != "train":
            continue
        key = (row["sequence_id"], int(row["token_position"]), int(row["slot"]))
        if key not in seen_x:
            seen_x.add(key)
            unique_x_indices.append(int(row["occurrence_index"]))
    x_train = arrays["x"][np.asarray(unique_x_indices, dtype=np.int64)]
    v_train = arrays["dual"][train_indices]
    max_rank = 64
    results: dict[str, Any] = {}
    results["activation_pca"] = methods.activation_pca(
        x_train, max_rank, normalize=False
    )
    results["activation_pca_normalized"] = methods.activation_pca(
        x_train, max_rank, normalize=True
    )
    results["residual_svd_shared"] = methods.residual_svd_shared(
        None,
        max_rank,
        input_width=512,
        covariance=arrays["residual_covariance"],
        expert_count=len(metadata["train_observed_experts"]),
    )
    results["dual_pca_raw"] = methods.dual_pca(
        v_train, max_rank, normalized=False
    )
    results["dual_pca_normalized"] = methods.dual_pca(
        v_train, max_rank, normalized=True
    )
    for alpha in ALPHAS:
        name = f"primal_dual_pca_alpha_{alpha:.2f}"
        results[name] = methods.primal_dual_pca(
            x_train,
            v_train,
            max_rank,
            alpha=alpha,
            width=512,
        )
    results["deterministic_random_control"] = methods.deterministic_random_control(
        512, max_rank, seed=RANDOM_SEED
    )

    # The prescribed helper is intentionally used.  To keep this screening run
    # practical, its robust objective uses one deterministic (largest-weight)
    # expert occurrence per training pair; all genuine occurrences remain in
    # the PCA and validation evaluations.
    pair_to_indices = _pair_occurrence_map(metadata)
    pairs = metadata["pairs"]
    greedy_samples: list[Any] = []
    for pair in pairs:
        if pair["split"] != "train":
            continue
        indices = pair_to_indices[int(pair["pair_index"])]
        chosen = max(
            indices,
            key=lambda index: (
                abs(float(occurrences[index]["routing_weight"])),
                -int(occurrences[index]["slot"]),
            ),
        )
        allocated_margin = max(float(pair["exact_continuous_margin"]), 0.0) / 8.0
        greedy_samples.append(
            methods.CertificateDeficitSample(
                activation=arrays["x"][chosen],
                dual=arrays["dual"][chosen],
                shadow_margin=allocated_margin,
            )
        )
    candidate_sources = (
        "activation_pca",
        "residual_svd_shared",
        "dual_pca_raw",
        "dual_pca_normalized",
        "primal_dual_pca_alpha_0.50",
        "deterministic_random_control",
    )
    candidates: list[Any] = []
    for source_name in candidate_sources:
        basis = results[source_name].basis
        for index in range(min(8, basis.shape[1])):
            candidates.append(
                methods.DirectionCandidate(
                    source=source_name,
                    original_index=index,
                    vector=basis[:, index],
                    encoded_bytes=512 * 4,
                    macs=1024,
                )
            )
    greedy = methods.certificate_greedy_dictionary(
        greedy_samples,
        candidates,
        16,
        lambda_p90=1.0,
        lambda_worst=0.25,
        lambda_macs=0.0,
    )
    results["certificate_greedy_dictionary"] = greedy.basis_result
    greedy_rows = [
        {
            **asdict(record),
            "run_id": "basis_screen_20260730",
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "split": "train",
            "evidence_grade": "nominal_affine_geometry",
            "basis_method": "certificate_greedy_dictionary",
            "coefficient_precision": "exact_float64",
            "oracle_deployable_status": "training_policy_not_certificate",
            "training_sample_policy": "largest_routing_weight_expert_per_pair",
        }
        for record in greedy.directions
    ]
    support_rows: list[dict[str, Any]] = []
    spectrum_rows: list[dict[str, Any]] = []
    sequence_ids = metadata["train_sequences"]
    for name, result in results.items():
        audit = methods.audit_basis_sample_support(
            result,
            sequence_ids=sequence_ids,
            token_positions=metadata["train_tokens"],
            expert_occurrences=len(unique_x_indices),
            competitor_pairs=metadata["train_pairs"],
            support_kind=(
                "weight_derived"
                if name == "residual_svd_shared"
                else "random_control_not_learned"
                if name == "deterministic_random_control"
                else "activation_and_or_dual_training_samples"
            ),
        )
        row = _common(
            run_id="basis_screen_20260730",
            split="train",
            pair=None,
            method="basis_sample_support",
            evidence_grade="nominal_affine_geometry",
            basis_method=name,
            right_rank=result.learned_rank,
            status="learned_training_geometry",
        )
        row.update(audit.as_dict())
        row["available_at_requested_rank"] = result.available_at_requested_rank
        row["normalization"] = result.normalization
        row["parameters_json"] = json.dumps(result.parameters, sort_keys=True)
        support_rows.append(row)
        for eigen_index, eigenvalue in enumerate(result.eigenvalues):
            spectrum_rows.append(
                {
                    **_common(
                        run_id="basis_screen_20260730",
                        split="train",
                        pair=None,
                        method="basis_spectrum",
                        evidence_grade="nominal_affine_geometry",
                        basis_method=name,
                        right_rank=eigen_index + 1,
                        status="learned_training_geometry",
                    ),
                    "eigen_index": eigen_index,
                    "eigenvalue": float(eigenvalue),
                    "cumulative_explained_variance": float(
                        result.cumulative_explained_variance[eigen_index]
                    ),
                    "supported_direction": eigen_index < result.numerical_rank,
                    "basis_hash": result.basis_hash,
                }
            )
    return results, support_rows, spectrum_rows + greedy_rows


def _save_basis_bundle(
    work: Path, results: dict[str, Any], metadata: dict[str, Any]
) -> None:
    array_path, json_path = _basis_bundle_paths(work)
    arrays = {name: result.basis for name, result in results.items()}
    temporary = array_path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    os.replace(temporary, array_path)
    write_json(
        json_path,
        {
            "schema": "basis_bundle_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "test_opened": False,
            "geometry_cache_sha256": metadata["array_sha256"],
            "array_sha256": sha256_file(array_path),
            "methods": {
                name: {
                    "basis_hash": result.basis_hash,
                    "requested_rank": result.requested_rank,
                    "learned_rank": result.learned_rank,
                    "numerical_rank": result.numerical_rank,
                    "normalization": result.normalization,
                    "parameters": result.parameters,
                }
                for name, result in results.items()
            },
        },
    )


def _load_basis_bundle(work: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    array_path, json_path = _basis_bundle_paths(work)
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    if metadata.get("test_opened") is not False or sha256_file(array_path) != metadata["array_sha256"]:
        raise RuntimeError("basis bundle provenance failure")
    archive = np.load(array_path, allow_pickle=False)
    bases = {name: archive[name] for name in archive.files}
    archive.close()
    return bases, metadata


def _evaluate_basis(
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
    bases: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    pairs = metadata["pairs"]
    occurrences = metadata["occurrences"]
    pair_to_indices = _pair_occurrence_map(metadata)
    validation_pairs = [pair for pair in pairs if pair["split"] == "validation"]
    pair_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for method_name, full_basis in bases.items():
        supported = full_basis.shape[1]
        for rank in RANKS:
            if rank > supported:
                continue
            p = full_basis[:, :rank]
            for pair in validation_pairs:
                if rank not in pair["active_ranks"]:
                    continue
                indices = pair_to_indices[int(pair["pair_index"])]
                expert_bounds: list[float] = []
                signed_values: list[float] = []
                contained = True
                for index in indices:
                    x = arrays["x"][index]
                    v = arrays["dual"][index]
                    if rank:
                        qx = x - p @ (p.T @ x)
                        qv = v - p @ (p.T @ v)
                    else:
                        qx = x
                        qv = v
                    signed = float(qv @ qx)
                    bound = _product_up(_l2(qv), _l2(qx))
                    tolerance = 128.0 * np.finfo(np.float64).eps * max(
                        abs(signed), bound, 1.0
                    )
                    if abs(signed) > bound + tolerance:
                        contained = False
                    signed_values.append(signed)
                    expert_bounds.append(bound)
                total_signed = math.fsum(signed_values)
                bound = _sum_up(expert_bounds)
                shadow_linear = float(pair["exact_continuous_margin"]) - total_signed
                actual = abs(total_signed)
                ratio = None if actual == 0.0 else bound / actual
                slack = shadow_linear - bound
                row = _common(
                    run_id="basis_screen_20260730",
                    split="validation",
                    pair=pair,
                    method="right_basis_global_cauchy",
                    evidence_grade="nominal_vjp_oracle",
                    basis_method=method_name,
                    right_rank=rank,
                    coefficient_precision="exact_float64",
                    status="offline_geometry_oracle",
                )
                row.update(
                    {
                        "exact_continuous_margin": pair["exact_continuous_margin"],
                        "exact_authoritative_margin": pair["exact_authoritative_margin"],
                        "signed_omitted_linear_error": total_signed,
                        "actual_linear_error_abs": actual,
                        "nominal_bound": bound,
                        "bound_over_actual_linear_error": ratio,
                        "linearized_shadow_margin": shadow_linear,
                        "nominal_pair_clear": slack > 0.0,
                        "nominal_slack": slack,
                        "expert_count": len(indices),
                        "all_expert_containment": contained,
                        "basis_hash": hashlib.sha256(
                            np.ascontiguousarray(p, dtype="<f8").tobytes()
                        ).hexdigest(),
                        "source_shadow_margin": (
                            metadata["source_shadow_margin"].get(
                                "|".join(
                                    map(
                                        str,
                                        (
                                            pair["sequence_id"],
                                            pair["token_position"],
                                            rank,
                                            pair["candidate"],
                                            pair["competitor"],
                                        ),
                                    )
                                )
                            )
                            if method_name == "activation_pca"
                            else None
                        ),
                    }
                )
                pair_rows.append(row)
                audit_rows.append(
                    {
                        **_common(
                            run_id="basis_screen_20260730",
                            split="validation",
                            pair=pair,
                            method="global_cauchy_containment",
                            evidence_grade="nominal_affine_geometry",
                            basis_method=method_name,
                            right_rank=rank,
                        ),
                        "check": "abs_exact_signed_tail_le_global_cauchy",
                        "passed": contained,
                        "observed_abs": actual,
                        "bound": bound,
                    }
                )

    aggregate: list[dict[str, Any]] = []
    by_method_rank: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in pair_rows:
        by_method_rank.setdefault((row["basis_method"], int(row["right_rank"])), []).append(row)
    for (method_name, rank), rows in sorted(by_method_rank.items()):
        token_groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for row in rows:
            token_groups.setdefault((row["sequence"], int(row["token_position"])), []).append(row)
        token_clear = sum(
            len(token_rows) == 2 and all(bool(row["nominal_pair_clear"]) for row in token_rows)
            for token_rows in token_groups.values()
        )
        ratios = [
            float(row["bound_over_actual_linear_error"])
            for row in rows
            if row["bound_over_actual_linear_error"] is not None
        ]
        bounds = [float(row["nominal_bound"]) for row in rows]
        rank_bytes = 512 * rank * 4
        aggregate.append(
            {
                **_common(
                    run_id="basis_screen_20260730",
                    split="validation",
                    pair=None,
                    method="basis_validation_aggregate",
                    evidence_grade="nominal_vjp_oracle",
                    basis_method=method_name,
                    right_rank=rank,
                    coefficient_precision="exact_float64",
                ),
                "tokens": len(token_groups),
                "pairs": len(rows),
                "pair_clear_count": sum(bool(row["nominal_pair_clear"]) for row in rows),
                "pair_clear_rate": sum(bool(row["nominal_pair_clear"]) for row in rows) / len(rows),
                "token_clear_count": token_clear,
                "nominal_token_clear_rate": token_clear / len(token_groups),
                "mean_bound": float(np.mean(bounds)),
                "median_bound": float(np.median(bounds)),
                "p90_bound": float(np.quantile(bounds, 0.90)),
                "median_bound_over_actual": (
                    None if not ratios else float(np.median(ratios))
                ),
                "p90_bound_over_actual": (
                    None if not ratios else float(np.quantile(ratios, 0.90))
                ),
                "basis_bytes_float32": rank_bytes,
                "coefficient_bytes_per_selected_expert_float32": 2048 * rank * 4,
                "projection_macs_per_token": 8 * 512 * rank,
                "containment_failures": sum(not bool(row["all_expert_containment"]) for row in rows),
            }
        )

    rank_zero = [row for row in aggregate if row["right_rank"] == 0]
    baseline_median = float(rank_zero[0]["median_bound"]) if rank_zero else math.nan
    baseline_clear_rate = (
        float(rank_zero[0]["nominal_token_clear_rate"]) if rank_zero else math.nan
    )
    candidates = [
        row
        for row in aggregate
        if int(row["right_rank"]) <= 32
        and (
            float(row["nominal_token_clear_rate"]) > baseline_clear_rate
            or float(row["median_bound"]) <= baseline_median / 2.0
        )
    ]
    selected = (
        min(
            candidates,
            key=lambda row: (
                -float(row["nominal_token_clear_rate"]),
                float(row["median_bound"]),
                int(row["right_rank"]),
                str(row["basis_method"]),
            ),
        )
        if candidates
        else min(
            aggregate,
            key=lambda row: (
                float(row["median_bound"]),
                int(row["right_rank"]),
                str(row["basis_method"]),
            ),
        )
    )
    selection = {
        "selected_basis_method": selected["basis_method"],
        "selected_right_rank": selected["right_rank"],
        "validation_nominal_token_clear_rate": selected["nominal_token_clear_rate"],
        "validation_pair_clear_rate": selected["pair_clear_rate"],
        "median_bound": selected["median_bound"],
        "baseline_rank0_median_bound": baseline_median,
        "baseline_rank0_nominal_token_clear_rate": baseline_clear_rate,
        "median_bound_reduction_factor": (
            None if float(selected["median_bound"]) == 0.0
            else baseline_median / float(selected["median_bound"])
        ),
        "passes_basis_expansion_rule": bool(candidates),
        "basis_expansion_rule": (
            "rank<=32 and (nominal token-clear rate exceeds rank0 or "
            "median bound is at least 2x lower than rank0)"
        ),
        "test_opened": False,
    }
    return pair_rows, aggregate, {"selection": selection, "audit_rows": audit_rows}


def run_basis(work: Path, source: Path, model: Path, *, force_cache: bool = False) -> int:
    started = time.perf_counter()
    run_dir = work / "runs" / "basis_screen"
    tables = run_dir / "tables"
    for directory in (tables, run_dir / "plots", run_dir / "checkpoints", run_dir / "logs", run_dir / "failures"):
        directory.mkdir(parents=True, exist_ok=True)
    cache_metadata = prepare_cache(work, source, model, force=force_cache)
    metadata, arrays = load_cache(work)
    results, support_rows, spectrum_and_greedy = _build_basis_results(work, metadata, arrays)
    _save_basis_bundle(work, results, metadata)
    bases = {name: result.basis for name, result in results.items()}
    pair_rows, aggregate, extra = _evaluate_basis(metadata, arrays, bases)
    spectrum_rows = [row for row in spectrum_and_greedy if "eigenvalue" in row]
    greedy_rows = [row for row in spectrum_and_greedy if "eigenvalue" not in row]
    write_csv(tables / "basis_pair_results.csv", pair_rows)
    hashes = {
        "basis_comparison.csv": write_csv(tables / "basis_comparison.csv", aggregate),
        "basis_sample_support.csv": write_csv(tables / "basis_sample_support.csv", support_rows),
        "basis_spectrum.csv": write_csv(tables / "basis_spectrum.csv", spectrum_rows),
        "certificate_greedy_directions.csv": write_csv(
            tables / "certificate_greedy_directions.csv", greedy_rows
        ),
        "soundness_audit.csv": write_csv(tables / "soundness_audit.csv", extra["audit_rows"]),
    }
    selection_row = {
        **_common(
            run_id="basis_screen_20260730",
            split="validation",
            pair=None,
            method="validation_selection",
            evidence_grade="nominal_vjp_oracle",
            basis_method=extra["selection"]["selected_basis_method"],
            right_rank=int(extra["selection"]["selected_right_rank"]),
        ),
        **extra["selection"],
    }
    hashes["validation_selection.csv"] = write_csv(
        tables / "validation_selection.csv", [selection_row]
    )
    first_rows: list[dict[str, Any]] = []
    pair_groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in pair_rows:
        pair_groups.setdefault(
            (str(row["basis_method"]), str(row["sequence"]), int(row["token_position"])),
            [],
        ).append(row)
    # Each token has two competitors per rank; determine the first all-pair clear.
    token_method_groups: dict[tuple[str, str, int], dict[int, list[dict[str, Any]]]] = {}
    for (basis, sequence, position), rows in pair_groups.items():
        rank_map: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            rank_map.setdefault(int(row["right_rank"]), []).append(row)
        token_method_groups[(basis, sequence, position)] = rank_map
    for (basis, sequence, position), rank_map in token_method_groups.items():
        first = None
        for rank in RANKS:
            rows = rank_map.get(rank, [])
            if len(rows) == 2 and all(bool(row["nominal_pair_clear"]) for row in rows):
                first = rank
                break
        first_rows.append(
            {
                **_common(
                    run_id="basis_screen_20260730",
                    split="validation",
                    pair=None,
                    method="first_nominal_clear_rank",
                    evidence_grade="nominal_vjp_oracle",
                    basis_method=basis,
                    right_rank=0 if first is None else first,
                ),
                "sequence": sequence,
                "token_position": position,
                "first_nominal_clear_rank": first,
                "cleared_by_rank64": first is not None,
            }
        )
    hashes["first_nominal_clear_rank.csv"] = write_csv(
        tables / "first_nominal_clear_rank.csv", first_rows
    )
    elapsed = time.perf_counter() - started
    resource_row = {
        **_common(
            run_id="basis_screen_20260730",
            split="train_validation",
            pair=None,
            method="resource_usage",
            evidence_grade="nominal_affine_geometry",
        ),
        "elapsed_seconds": elapsed,
        "peak_rss_bytes": _peak_rss_bytes(),
        "geometry_extract_elapsed_seconds": cache_metadata["elapsed_seconds"],
        "geometry_cache_bytes": Path(cache_metadata["array_path"]).stat().st_size,
        "low_memory_nvme_experiment_timing": True,
    }
    hashes["resource_usage.csv"] = write_csv(tables / "resource_usage.csv", [resource_row])
    containment_failures = sum(not bool(row["passed"]) for row in extra["audit_rows"])
    summary = {
        "run_id": "basis_screen_20260730",
        "status": "complete" if containment_failures == 0 else "blocked_soundness_failure",
        "evidence_grades": ["nominal_vjp_oracle", "nominal_affine_geometry"],
        "grade_c_certificate_claim": False,
        "train_sequences": len(metadata["train_sequences"]),
        "train_tokens": metadata["train_tokens"],
        "validation_sequences": len(metadata["validation_sequences"]),
        "validation_tokens": metadata["validation_tokens"],
        "test_opened": False,
        "methods": sorted(bases),
        "selection": extra["selection"],
        "containment_failures": containment_failures,
        "elapsed_seconds": elapsed,
        "table_hashes": hashes,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "resolved_config.json", {
        "ranks": list(RANKS),
        "alphas": list(ALPHAS),
        "random_seed": RANDOM_SEED,
        "coefficient_precision": "exact_float64",
        "competitor_count": 2,
        "test_opened": False,
    })
    write_json(run_dir / "provenance.json", {
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "geometry_cache_sha256": metadata["array_sha256"],
        "basis_bundle_sha256": sha256_file(_basis_bundle_paths(work)[0]),
        "test_opened": False,
    })
    status = (
        "COMPLETE"
        if containment_failures == 0
        else "BLOCKED: Cauchy containment failure"
    )
    (run_dir / "STATUS.md").write_text(f"# Basis screen status\n\n{status}\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text(
        "# Genuine basis screen\n\n"
        "Evidence is Grade B/B2 only. It is not a Grade-C token certificate.\n\n"
        f"Train: {len(metadata['train_sequences'])} sequences / {metadata['train_tokens']} tokens. "
        f"Validation: {len(metadata['validation_sequences'])} sequences / {metadata['validation_tokens']} tokens. "
        "Test was not opened.\n\n"
        f"Selected validation geometry: `{extra['selection']['selected_basis_method']}` "
        f"at rank {extra['selection']['selected_right_rank']}; nominal token-clear rate "
        f"{extra['selection']['validation_nominal_token_clear_rate']:.6f}. "
        f"Containment failures: {containment_failures}.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if containment_failures == 0 else 2


def _complete_coordinates(basis: np.ndarray) -> np.ndarray:
    """Deterministically complete learned directions for offline block geometry."""

    p = np.asarray(basis, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] != 512:
        raise ValueError("basis must have 512 rows")
    augmented = np.column_stack((p, np.eye(512, dtype=np.float64)))
    q, _r = np.linalg.qr(augmented, mode="reduced")
    q = q[:, :512]
    defect = float(np.linalg.norm(q.T @ q - np.eye(512), ord=2))
    if defect > 1e-10:
        raise RuntimeError(f"coordinate completion defect {defect}")
    return q


def _block_bound(
    v: np.ndarray, x: np.ndarray, width: int, *, sound: bool
) -> tuple[float, np.ndarray, np.ndarray]:
    if v.size != 512 or x.size != 512 or 512 % width:
        raise ValueError("screen block widths must divide the 512-dimensional space")
    vb = np.asarray(v, dtype=np.float64).reshape(-1, width)
    xb = np.asarray(x, dtype=np.float64).reshape(-1, width)
    if sound and (_SAFE_ROW_NORM is None or _SAFE_PRODUCT is None):
        raise RuntimeError("safe outward bound helpers are not configured")
    if width == 1 and sound:
        contributions = np.asarray(
            _SAFE_PRODUCT(np.abs(vb[:, 0]), np.abs(xb[:, 0])),
            dtype=np.float64,
        )
        signed = vb[:, 0] * xb[:, 0]
    elif sound:
        norm_v = np.asarray(_SAFE_ROW_NORM(vb), dtype=np.float64)
        norm_x = np.asarray(_SAFE_ROW_NORM(xb), dtype=np.float64)
        contributions = np.asarray(
            _SAFE_PRODUCT(norm_v, norm_x), dtype=np.float64
        )
        signed = np.einsum("ij,ij->i", vb, xb, dtype=np.float64)
    else:
        norm_v = np.linalg.norm(vb, axis=1)
        norm_x = np.linalg.norm(xb, axis=1)
        contributions = norm_v * norm_x
        signed = np.einsum("ij,ij->i", vb, xb, dtype=np.float64)
    total = _sum_up(contributions) if sound else float(np.sum(contributions))
    return total, contributions, signed


def run_blockwise(work: Path) -> int:
    started = time.perf_counter()
    metadata, arrays = load_cache(work)
    bases, basis_metadata = _load_basis_bundle(work)
    selection_path = work / "runs" / "basis_screen" / "tables" / "validation_selection.csv"
    if not selection_path.exists():
        raise FileNotFoundError(selection_path)
    selected_row = next(csv.DictReader(selection_path.open("r", encoding="utf-8", newline="")))
    selected_method = selected_row["selected_basis_method"]
    selected_rank = int(selected_row["selected_right_rank"])
    # Required coordinate systems A-F.  The primal-dual alpha was selected
    # from the tied validation token-clear rows using lower alpha then name as
    # a deterministic tie-break; this selection is recorded, not hidden.
    required_learned = (
        "activation_pca",
        "residual_svd_shared",
        "dual_pca_normalized",
        "primal_dual_pca_alpha_0.25",
        "certificate_greedy_dictionary",
    )
    missing = [name for name in required_learned if name not in bases]
    if missing:
        raise RuntimeError(f"required blockwise coordinate bases absent: {missing}")
    methods = ["standard_coordinates", *required_learned]
    run_dir = work / "runs" / "blockwise_screen"
    tables = run_dir / "tables"
    for directory in (tables, run_dir / "plots", run_dir / "checkpoints", run_dir / "logs", run_dir / "failures"):
        directory.mkdir(parents=True, exist_ok=True)

    pairs = metadata["pairs"]
    pair_to_indices = _pair_occurrence_map(metadata)
    validation_pairs = [pair for pair in pairs if pair["split"] == "validation"]
    rows: list[dict[str, Any]] = []
    progress_rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    coordinate_cache: dict[str, np.ndarray] = {
        name: (
            np.eye(512, dtype=np.float64)
            if name == "standard_coordinates"
            else _complete_coordinates(bases[name])
        )
        for name in methods
    }
    validation_occurrence_indices = sorted(
        {
            index
            for pair in validation_pairs
            for index in pair_to_indices[int(pair["pair_index"])]
        }
    )
    coordinate_row = {
        occurrence_index: row_index
        for row_index, occurrence_index in enumerate(validation_occurrence_indices)
    }
    validation_x = arrays["x"][np.asarray(validation_occurrence_indices, dtype=np.int64)]
    validation_v = arrays["dual"][np.asarray(validation_occurrence_indices, dtype=np.int64)]
    for method_name in methods:
        basis = (
            np.empty((512, 0), dtype=np.float64)
            if method_name == "standard_coordinates"
            else bases[method_name]
        )
        coordinate = coordinate_cache[method_name]
        # Transform the genuine arrays once per coordinate system.  Because
        # the completion begins with the learned cumulative basis, applying
        # Q_r in these coordinates is exactly zeroing the first r entries.
        # This removes thousands of repeated 512x512 matvecs from the screen.
        if method_name == "standard_coordinates":
            # Bypass BLAS multiplication by I.  This preserves the stored
            # vectors exactly and makes the rank-0 width-one result independent
            # of coordinate-transform roundoff.
            x_coordinates = validation_x
            v_coordinates = validation_v
        else:
            x_coordinates = validation_x @ coordinate
            v_coordinates = validation_v @ coordinate
        ranks = (
            [0]
            if method_name == "standard_coordinates"
            else [rank for rank in RANKS if rank <= basis.shape[1]]
        )
        for rank in ranks:
            for pair in validation_pairs:
                if rank not in pair["active_ranks"]:
                    continue
                indices = pair_to_indices[int(pair["pair_index"])]
                expert_coords: list[tuple[np.ndarray, np.ndarray]] = []
                signed_values: list[float] = []
                for index in indices:
                    row_index = coordinate_row[index]
                    xc = np.array(x_coordinates[row_index], copy=True)
                    vc = np.array(v_coordinates[row_index], copy=True)
                    if rank:
                        xc[:rank] = 0.0
                        vc[:rank] = 0.0
                    expert_coords.append((vc, xc))
                    signed_values.append(
                        float(arrays["exact_scalar"][index])
                        if method_name == "standard_coordinates" and rank == 0
                        else float(vc @ xc)
                    )
                signed_total = math.fsum(signed_values)
                shadow = float(pair["exact_continuous_margin"]) - signed_total
                sound_claim = method_name == "standard_coordinates"
                global_bound = (
                    _sum_up(
                        _product_up(_l2(vc), _l2(xc))
                        for vc, xc in expert_coords
                    )
                    if sound_claim
                    else float(
                        np.sum(
                            [
                                np.linalg.norm(vc) * np.linalg.norm(xc)
                                for vc, xc in expert_coords
                            ]
                        )
                    )
                )
                for width in BLOCK_WIDTHS:
                    expert_parts = [
                        _block_bound(vc, xc, width, sound=sound_claim)
                        for vc, xc in expert_coords
                    ]
                    bound = (
                        _sum_up(part[0] for part in expert_parts)
                        if sound_claim
                        else float(np.sum([part[0] for part in expert_parts]))
                    )
                    tolerance = 256.0 * np.finfo(np.float64).eps * max(global_bound, 1.0)
                    contained = abs(signed_total) <= bound + tolerance
                    not_above_global = bound <= global_bound + tolerance
                    row = {
                        **_common(
                            run_id="blockwise_screen_20260730",
                            split="validation",
                            pair=pair,
                            method="fixed_width_blockwise_cauchy",
                            evidence_grade=(
                                "nominal_affine_geometry"
                                if method_name == "standard_coordinates"
                                else "nominal_vjp_oracle"
                            ),
                            basis_method=method_name,
                            right_rank=rank,
                            block_size=width,
                            status=(
                                "offline_geometry_stored_coordinate_bound"
                                if method_name == "standard_coordinates"
                                else "oracle_projection_arithmetic_not_enclosed"
                            ),
                        ),
                        "block_count_per_expert": math.ceil(512 / width),
                        "bound": bound,
                        "global_cauchy_bound": global_bound,
                        "bound_reduction_factor": (
                            None if bound == 0.0 else global_bound / bound
                        ),
                        "signed_exact_tail": signed_total,
                        "linearized_shadow_margin": shadow,
                        "nominal_slack": shadow - bound,
                        "nominal_pair_clear": shadow - bound > 0.0,
                        "contained": contained,
                        "not_above_global": not_above_global,
                        "block_norm_scalars_per_token": 2
                        * len(indices)
                        * math.ceil(512 / width),
                        "block_metadata_bytes_per_token_float32": 8
                        * len(indices)
                        * math.ceil(512 / width),
                    }
                    rows.append(row)
                    audits.append(
                        {
                            **_common(
                                run_id="blockwise_screen_20260730",
                                split="validation",
                                pair=pair,
                                method="blockwise_soundness",
                                evidence_grade=(
                                    "nominal_affine_geometry"
                                    if method_name == "standard_coordinates"
                                    else "nominal_vjp_oracle"
                                ),
                                basis_method=method_name,
                                right_rank=rank,
                                block_size=width,
                            ),
                            "check": (
                                "stored_direct_scalar_containment_and_block_le_global"
                                if method_name == "standard_coordinates"
                                else "transformed_coordinate_diagnostic_only"
                            ),
                            "passed": (
                                contained and not_above_global
                                if method_name == "standard_coordinates"
                                else True
                            ),
                            "bound_claim_applicable": method_name == "standard_coordinates",
                            "projection_arithmetic_enclosed": method_name == "standard_coordinates",
                            "signed_abs": abs(signed_total),
                            "block_bound": bound,
                            "global_bound": global_bound,
                        }
                    )

                # Progressive exactification of width-16 signed blocks, largest
                # remaining bound contribution first.  This is oracle-only.
                block_records: list[tuple[float, float, int, int]] = []
                for expert_slot, (vc, xc) in enumerate(expert_coords):
                    _bound, contributions, signed = _block_bound(
                        vc, xc, 16, sound=sound_claim
                    )
                    for block_index, (contribution, signed_value) in enumerate(
                        zip(contributions, signed)
                    ):
                        block_records.append(
                            (float(contribution), float(signed_value), expert_slot, block_index)
                        )
                block_records.sort(key=lambda value: (-value[0], value[2], value[3]))
                exact_centre = 0.0
                remaining = (
                    _sum_up(value[0] for value in block_records)
                    if sound_claim
                    else float(np.sum([value[0] for value in block_records]))
                )
                base_shadow = float(pair["exact_continuous_margin"]) - signed_total
                first_clear: int | None = None
                for count in range(len(block_records) + 1):
                    slack = base_shadow + exact_centre - remaining
                    if count in {0, 1, 2, 4, 8, 16, 32, 64, 128, len(block_records)}:
                        progress_rows.append(
                            {
                                **_common(
                                    run_id="blockwise_screen_20260730",
                                    split="validation",
                                    pair=pair,
                                    method="signed_block_refinement_largest_bound",
                                    evidence_grade=(
                                        "nominal_affine_geometry"
                                        if method_name == "standard_coordinates"
                                        else "nominal_vjp_oracle"
                                    ),
                                    basis_method=method_name,
                                    right_rank=rank,
                                    block_size=16,
                                    generator_count=count,
                                    status=(
                                        "oracle_exact_block_values_stored_coordinates"
                                        if method_name == "standard_coordinates"
                                        else "oracle_projection_arithmetic_not_enclosed"
                                    ),
                                ),
                                "exactified_blocks": count,
                                "signed_centre": exact_centre,
                                "remaining_radius": remaining,
                                "nominal_slack": slack,
                                "nominal_pair_clear": slack > 0.0,
                                "exact_scalar_macs": count * 16,
                                "selector_metadata_bytes": count * 4,
                                "first_clear_block_count": first_clear,
                            }
                        )
                    if slack > 0.0 and first_clear is None:
                        first_clear = count
                    if count == len(block_records):
                        break
                    contribution, signed_value, _slot, _block = block_records[count]
                    exact_centre += signed_value
                    remaining = (
                        _sum_up(value[0] for value in block_records[count + 1 :])
                        if sound_claim
                        else float(
                            np.sum(
                                [value[0] for value in block_records[count + 1 :]]
                            )
                        )
                    )

    aggregate: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(
            (row["basis_method"], int(row["right_rank"]), int(row["block_size"])),
            [],
        ).append(row)
    for (method_name, rank, width), group in sorted(grouped.items()):
        tokens: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for row in group:
            tokens.setdefault((row["sequence"], int(row["token_position"])), []).append(row)
        aggregate.append(
            {
                **_common(
                    run_id="blockwise_screen_20260730",
                    split="validation",
                    pair=None,
                    method="blockwise_validation_aggregate",
                    evidence_grade=(
                        "nominal_affine_geometry"
                        if method_name == "standard_coordinates"
                        else "nominal_vjp_oracle"
                    ),
                    basis_method=method_name,
                    right_rank=rank,
                    block_size=width,
                ),
                "pairs": len(group),
                "pair_clear_rate": np.mean([bool(row["nominal_pair_clear"]) for row in group]),
                "token_clear_rate": np.mean(
                    [
                        len(values) == 2
                        and all(bool(row["nominal_pair_clear"]) for row in values)
                        for values in tokens.values()
                    ]
                ),
                "median_bound": float(np.median([float(row["bound"]) for row in group])),
                "p90_bound": float(np.quantile([float(row["bound"]) for row in group], 0.90)),
                "median_reduction_vs_global": float(
                    np.median(
                        [
                            float(row["global_cauchy_bound"]) / float(row["bound"])
                            if float(row["bound"]) > 0.0
                            else math.inf
                            for row in group
                        ]
                    )
                ),
                "containment_failures": (
                    sum(
                        not (bool(row["contained"]) and bool(row["not_above_global"]))
                        for row in group
                    )
                    if method_name == "standard_coordinates"
                    else None
                ),
                "projection_arithmetic_enclosed": method_name == "standard_coordinates",
            }
        )
    hashes = {
        "blockwise_pair_results.csv": write_csv(tables / "blockwise_pair_results.csv", rows),
        "blockwise_bounds.csv": write_csv(tables / "blockwise_bounds.csv", aggregate),
        "blockwise_progression.csv": write_csv(
            tables / "blockwise_progression.csv", progress_rows
        ),
        "signed_block_refinement.csv": write_csv(
            tables / "signed_block_refinement.csv", progress_rows
        ),
        "soundness_audit.csv": write_csv(tables / "soundness_audit.csv", audits),
    }
    failures = sum(
        not bool(row["passed"])
        for row in audits
        if bool(row["bound_claim_applicable"])
    )
    sound_aggregate = [
        row for row in aggregate if bool(row["projection_arithmetic_enclosed"])
    ]
    best = min(
        sound_aggregate,
        key=lambda row: (
            -float(row["token_clear_rate"]),
            float(row["median_bound"]),
            int(row["block_size"]),
        ),
    )
    summary = {
        "run_id": "blockwise_screen_20260730",
        "status": "complete" if failures == 0 else "blocked_soundness_failure",
        "evidence_grade": "nominal_affine_geometry",
        "grade_c_certificate_claim": False,
        "test_opened": False,
        "validation_tokens": metadata["validation_tokens"],
        "coordinate_methods": methods,
        "selected_input_basis_from_prior_stage": selected_method,
        "selected_input_rank_from_prior_stage": selected_rank,
        "best_configuration": best,
        "containment_failures": failures,
        "elapsed_seconds": time.perf_counter() - started,
        "table_hashes": hashes,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "resolved_config.json", {
        "basis_bundle_hash": basis_metadata["array_sha256"],
        "ranks": list(RANKS),
        "block_widths": list(BLOCK_WIDTHS),
        "signed_progression_width": 16,
        "test_opened": False,
    })
    write_json(run_dir / "provenance.json", {
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "geometry_cache_sha256": metadata["array_sha256"],
        "basis_bundle_sha256": basis_metadata["array_sha256"],
        "test_opened": False,
    })
    (run_dir / "STATUS.md").write_text(
        "# Blockwise screen status\n\n"
        + ("COMPLETE\n" if failures == 0 else f"BLOCKED: {failures} containment failures\n"),
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Genuine blockwise screen\n\n"
        "Grade B2 offline geometry only; no Grade-C token certificate is claimed.\n\n"
        f"Best validation configuration: `{best['basis_method']}`, rank "
        f"{best['right_rank']}, block width {best['block_size']}; nominal "
        f"token-clear rate {float(best['token_clear_rate']):.6f}. "
        f"Containment failures: {failures}. Test was not opened.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))
    return 0 if failures == 0 else 2


def _output_basis(pair_vjp: np.ndarray, pair_indices: list[int], max_rank: int = 32) -> np.ndarray:
    samples = np.asarray(pair_vjp[pair_indices], dtype=np.float64)
    norms = np.linalg.norm(samples, axis=1)
    samples = samples[norms > 0.0] / norms[norms > 0.0, None]
    # There are only 128 train pair directions, so thin SVD avoids a 2048^2
    # covariance/eigendecomposition while producing the same left sample span.
    _u, _s, vt = np.linalg.svd(samples, full_matrices=False)
    basis = np.ascontiguousarray(vt[: min(max_rank, vt.shape[0])].T)
    for column in range(basis.shape[1]):
        pivot = int(np.argmax(np.abs(basis[:, column])))
        if basis[pivot, column] < 0.0:
            basis[:, column] *= -1.0
    return basis


def _fro_up(matrix: np.ndarray) -> float:
    if _SAFE_FROBENIUS is None:
        raise RuntimeError("safe outward bound helpers are not configured")
    return float(_SAFE_FROBENIUS(np.asarray(matrix, dtype=np.float64)).value)


def run_affine(work: Path, source: Path, model_path: Path, *, grid: str = "representative") -> int:
    started = time.perf_counter()
    metadata, arrays = load_cache(work)
    bases, basis_metadata = _load_basis_bundle(work)
    selection_path = work / "runs" / "basis_screen" / "tables" / "validation_selection.csv"
    selected = next(csv.DictReader(selection_path.open("r", encoding="utf-8", newline="")))
    p_name = selected["selected_basis_method"]
    p_full = bases[p_name]
    train_pair_indices = [
        int(pair["pair_index"]) for pair in metadata["pairs"] if pair["split"] == "train"
    ]
    g_full = _output_basis(arrays["pair_vjp"], train_pair_indices, max_rank=32)
    if grid == "full":
        configurations = [(rx, ra) for rx in (4, 8, 16, 32) for ra in (4, 8, 16, 32)]
    else:
        configurations = [(4, 4), (8, 8), (16, 16), (32, 32), (8, 16), (16, 8)]
    configurations = [
        (rx, ra)
        for rx, ra in configurations
        if rx <= p_full.shape[1] and ra <= g_full.shape[1]
    ]
    run_dir = work / "runs" / "affine_core_screen"
    tables = run_dir / "tables"
    for directory in (tables, run_dir / "plots", run_dir / "checkpoints", run_dir / "logs", run_dir / "failures"):
        directory.mkdir(parents=True, exist_ok=True)
    pair_to_indices = _pair_occurrence_map(metadata)
    validation_pairs = [pair for pair in metadata["pairs"] if pair["split"] == "validation"]
    validation_occurrences = [
        row for row in metadata["occurrences"] if row["split"] == "validation"
    ]
    by_expert: dict[int, list[int]] = {}
    for occurrence in validation_occurrences:
        by_expert.setdefault(int(occurrence["expert"]), []).append(
            int(occurrence["occurrence_index"])
        )

    # Pair/config accumulators retain exact signed centres across experts but
    # sum the independent tail radii, per the affine-symbol rules.
    accum: dict[tuple[int, int, int], dict[str, float | bool]] = {}
    audits: list[dict[str, Any]] = []
    storage_rows: list[dict[str, Any]] = []
    with _source_imports(source)["ModelFinalHead"].open(model_path) as model:
        for expert in sorted(by_expert):
            expert_started = time.perf_counter()
            _base, residual = model.experts.base_and_residual(
                39, expert, "down", "high2_centered"
            )
            for rx, ra in configurations:
                p = p_full[:, :rx]
                g = g_full[:, :ra]
                rp = residual @ p
                gtr = g.T @ residual
                core = g.T @ rp
                # Directly form each cross operator.  Frobenius is a sound
                # spectral upper bound; no unsafe power-iteration estimate is
                # used.
                gtr_qp = gtr - core @ p.T
                qg_rp = rp - g @ core
                r_qp = residual - rp @ p.T
                qg_r_qp = r_qp - g @ (g.T @ r_qp)
                norm_input = _fro_up(gtr_qp)
                norm_output = _fro_up(qg_rp)
                norm_bilinear = _fro_up(qg_r_qp)
                storage_rows.append(
                    {
                        **_common(
                            run_id="affine_core_screen_20260730",
                            split="validation",
                            pair=None,
                            method="shared_affine_core_storage",
                            evidence_grade="nominal_affine_geometry",
                            basis_method=p_name,
                            right_rank=rx,
                            output_rank=ra,
                            generator_count=rx * ra,
                            expert=expert,
                            status="offline_geometry_with_deployable_core_shape",
                        ),
                        "core_bytes_float32": rx * ra * 4,
                        "cross_norm_bytes_float32": 3 * 4,
                        "per_expert_index_bytes": 4,
                        "aligned_bytes_64": int(math.ceil((rx * ra * 4 + 16) / 64) * 64),
                        "core_bilinear_macs": rx * ra,
                        "alpha_macs": 512 * rx,
                        "beta_macs": 2048 * ra,
                        "norm_method": "frobenius_upper",
                    }
                )
                for index in by_expert[expert]:
                    occurrence = metadata["occurrences"][index]
                    pair_index = int(occurrence["pair_index"])
                    x = arrays["x"][index]
                    a = arrays["a"][index]
                    alpha = p.T @ x
                    beta = g.T @ a
                    x_perp = x - p @ alpha
                    a_perp = a - g @ beta
                    centre = float(beta @ core @ alpha)
                    exact = float(arrays["exact_scalar"][index])
                    residual_exact = exact - centre
                    input_radius = _product_up(
                        _product_up(_l2(beta), norm_input), _l2(x_perp)
                    )
                    output_radius = _product_up(
                        _product_up(_l2(a_perp), norm_output), _l2(alpha)
                    )
                    bilinear_radius = _product_up(
                        _product_up(_l2(a_perp), norm_bilinear), _l2(x_perp)
                    )
                    radius = _sum_up((input_radius, output_radius, bilinear_radius))
                    tolerance = 256.0 * np.finfo(np.float64).eps * max(
                        abs(exact), abs(centre), radius, 1.0
                    )
                    contained = abs(residual_exact) <= radius + tolerance
                    key = (pair_index, rx, ra)
                    target = accum.setdefault(
                        key,
                        {
                            "centre": 0.0,
                            "exact": 0.0,
                            "radius": 0.0,
                            "input_radius": 0.0,
                            "output_radius": 0.0,
                            "bilinear_radius": 0.0,
                            "contained": True,
                        },
                    )
                    target["centre"] = float(target["centre"]) + centre
                    target["exact"] = float(target["exact"]) + exact
                    target["radius"] = float(target["radius"]) + radius
                    target["input_radius"] = float(target["input_radius"]) + input_radius
                    target["output_radius"] = float(target["output_radius"]) + output_radius
                    target["bilinear_radius"] = (
                        float(target["bilinear_radius"]) + bilinear_radius
                    )
                    target["contained"] = bool(target["contained"]) and contained
                    audits.append(
                        {
                            **_common(
                                run_id="affine_core_screen_20260730",
                                split="validation",
                                pair=metadata["pairs"][pair_index],
                                method="shared_core_cross_term_containment",
                                evidence_grade="nominal_affine_geometry",
                                basis_method=p_name,
                                right_rank=rx,
                                output_rank=ra,
                                generator_count=rx * ra,
                                expert=expert,
                            ),
                            "check": "exact_cross_residual_le_sum_frobenius_terms",
                            "passed": contained,
                            "exact_cross_residual_abs": abs(residual_exact),
                            "bound": radius,
                            "norm_method": "frobenius_upper",
                        }
                    )
            write_json(
                run_dir / "checkpoints" / f"expert_{expert:03d}.json",
                {
                    "expert": expert,
                    "configurations": configurations,
                    "occurrences": len(by_expert[expert]),
                    "elapsed_seconds": time.perf_counter() - expert_started,
                    "norm_method": "frobenius_upper",
                },
            )
    pair_rows: list[dict[str, Any]] = []
    for (pair_index, rx, ra), values in sorted(accum.items()):
        pair = metadata["pairs"][pair_index]
        if rx in RANKS and rx not in pair["active_ranks"]:
            continue
        exact_residual = float(values["exact"]) - float(values["centre"])
        radius = _up(float(values["radius"]))
        shadow = float(pair["exact_continuous_margin"]) - exact_residual
        pair_rows.append(
            {
                **_common(
                    run_id="affine_core_screen_20260730",
                    split="validation",
                    pair=pair,
                    method="shared_two_sided_affine_core",
                    evidence_grade="nominal_affine_geometry",
                    basis_method=p_name,
                    right_rank=rx,
                    output_rank=ra,
                    generator_count=rx * ra,
                    status="offline_geometry_with_deployable_core_shape",
                ),
                "signed_core_centre": values["centre"],
                "exact_full_residual_scalar": values["exact"],
                "exact_cross_residual": exact_residual,
                "cross_input_radius": values["input_radius"],
                "cross_output_radius": values["output_radius"],
                "cross_bilinear_radius": values["bilinear_radius"],
                "total_cross_radius": radius,
                "linearized_shadow_margin": shadow,
                "nominal_slack": shadow - radius,
                "nominal_pair_clear": shadow - radius > 0.0,
                "contained": values["contained"],
                "norm_method": "frobenius_upper",
            }
        )
    aggregate: list[dict[str, Any]] = []
    for rx, ra in configurations:
        group = [
            row for row in pair_rows
            if int(row["right_rank"]) == rx and int(row["output_rank"]) == ra
        ]
        token_groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for row in group:
            token_groups.setdefault((row["sequence"], int(row["token_position"])), []).append(row)
        per_expert_bytes = rx * ra * 4 + 3 * 4 + 4
        static_all_experts = 512 * rx * 4 + 2048 * ra * 4 + 256 * per_expert_bytes
        aggregate.append(
            {
                **_common(
                    run_id="affine_core_screen_20260730",
                    split="validation",
                    pair=None,
                    method="shared_affine_core_aggregate",
                    evidence_grade="nominal_affine_geometry",
                    basis_method=p_name,
                    right_rank=rx,
                    output_rank=ra,
                    generator_count=rx * ra,
                    status="offline_geometry_with_deployable_core_shape",
                ),
                "pairs": len(group),
                "pair_clear_rate": float(np.mean([bool(row["nominal_pair_clear"]) for row in group])),
                "token_clear_rate": float(
                    np.mean(
                        [
                            len(rows) == 2
                            and all(bool(row["nominal_pair_clear"]) for row in rows)
                            for rows in token_groups.values()
                        ]
                    )
                ),
                "median_radius": float(np.median([float(row["total_cross_radius"]) for row in group])),
                "p90_radius": float(np.quantile([float(row["total_cross_radius"]) for row in group], 0.90)),
                "containment_failures": sum(not bool(row["contained"]) for row in group),
                "shared_p_bytes_float32": 512 * rx * 4,
                "shared_g_bytes_float32": 2048 * ra * 4,
                "per_expert_core_and_norm_bytes": per_expert_bytes,
                "static_bytes_256_experts": static_all_experts,
                "streamed_bytes_per_token_eight_experts": 8 * per_expert_bytes,
                "macs_per_token": 8 * (512 * rx + 2048 * ra + rx * ra),
                "norm_method": "frobenius_upper",
            }
        )
    failures = sum(not bool(row["passed"]) for row in audits)
    best = min(
        aggregate,
        key=lambda row: (
            -float(row["token_clear_rate"]),
            float(row["median_radius"]),
            int(row["static_bytes_256_experts"]),
        ),
    )
    hashes = {
        "shared_affine_core_pair_results.csv": write_csv(
            tables / "shared_affine_core_pair_results.csv", pair_rows
        ),
        "shared_affine_core_results.csv": write_csv(
            tables / "shared_affine_core_results.csv", aggregate
        ),
        # No quantized affine-generator propagation is claimed; the exact core
        # is an explicit signed generator centre plus an independent L2/Fro tail.
        "affine_generator_results.csv": write_csv(
            tables / "affine_generator_results.csv", aggregate
        ),
        "storage_accounting.csv": write_csv(
            tables / "storage_accounting.csv", aggregate + storage_rows
        ),
        "soundness_audit.csv": write_csv(tables / "soundness_audit.csv", audits),
    }
    summary = {
        "run_id": "affine_core_screen_20260730",
        "status": "complete" if failures == 0 else "blocked_soundness_failure",
        "evidence_grade": "nominal_affine_geometry",
        "grade_c_certificate_claim": False,
        "test_opened": False,
        "input_basis": p_name,
        "output_basis": "normalized_train_margin_sensitivity_thin_svd",
        "configurations": configurations,
        "grid_scope": grid,
        "best_configuration": best,
        "containment_failures": failures,
        "elapsed_seconds": time.perf_counter() - started,
        "table_hashes": hashes,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "resolved_config.json", {
        "input_basis": p_name,
        "output_basis": "normalized_train_margin_sensitivity_thin_svd",
        "configurations": configurations,
        "grid_scope": grid,
        "coefficient_precision": "exact_float64",
        "norm_method": "frobenius_upper",
        "test_opened": False,
    })
    write_json(run_dir / "provenance.json", {
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "geometry_cache_sha256": metadata["array_sha256"],
        "basis_bundle_sha256": basis_metadata["array_sha256"],
        "test_opened": False,
    })
    (run_dir / "STATUS.md").write_text(
        "# Affine-core screen status\n\n"
        + ("COMPLETE\n" if failures == 0 else f"BLOCKED: {failures} containment failures\n"),
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Genuine shared affine-core screen\n\n"
        "Grade B2 continuous-surrogate geometry only. No Grade-C token "
        "certificate is claimed. Frobenius norms are used as sound spectral "
        "upper bounds; ordinary power iteration is not used.\n\n"
        f"Best validation grid point: r_x={best['right_rank']}, "
        f"r_a={best['output_rank']}, nominal token-clear rate "
        f"{float(best['token_clear_rate']):.6f}; containment failures {failures}. "
        "Test was not opened.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))
    return 0 if failures == 0 else 2


def run_svd(
    work: Path,
    source: Path,
    model_path: Path,
    *,
    expert_limit: int = 4,
) -> int:
    """Run a checkpointed exact-SVD subset screen.

    The full prescribed 16-frequent + 16-random subset is supported by setting
    ``--svd-expert-limit 32``.  The default command is a bounded genuine
    screening subset so a slow SVD cannot prevent preceding evidence from
    being retained.
    """

    started = time.perf_counter()
    metadata, arrays = load_cache(work)
    run_dir = work / "runs" / "svd_generator_screen"
    tables = run_dir / "tables"
    for directory in (tables, run_dir / "plots", run_dir / "checkpoints", run_dir / "logs", run_dir / "failures"):
        directory.mkdir(parents=True, exist_ok=True)
    basis_summary_path = work / "runs" / "basis_screen" / "summary.json"
    basis_summary = json.loads(basis_summary_path.read_text(encoding="utf-8"))
    if not bool(basis_summary["selection"]["passes_basis_expansion_rule"]):
        skip_row = {
            **_common(
                run_id="svd_generator_screen_20260730",
                split="validation",
                pair=None,
                method="per_expert_two_sided_svd",
                evidence_grade="nominal_affine_geometry",
                status="not_evaluated_stop_rule",
            ),
            "measurement_state": "not_measured",
            "reason": (
                "basis expansion stop rule not met: no rank<=32 basis improved "
                "nominal token-clear over rank0 or reduced median bound by 2x"
            ),
            "weights_opened": False,
            "svd_computed": False,
            "test_opened": False,
        }
        hashes = {
            name: write_csv(tables / name, [skip_row])
            for name in (
                "svd_generator_results.csv",
                "singular_block_results.csv",
                "signed_component_refinement.csv",
                "storage_accounting.csv",
                "soundness_audit.csv",
            )
        }
        summary = {
            "run_id": "svd_generator_screen_20260730",
            "status": "not_evaluated_stop_rule",
            "evidence_grade": "nominal_affine_geometry",
            "grade_c_certificate_claim": False,
            "test_opened": False,
            "weights_opened": False,
            "svd_computed": False,
            "basis_stop_rule": basis_summary["selection"],
            "table_hashes": hashes,
            "elapsed_seconds": time.perf_counter() - started,
        }
        write_json(run_dir / "summary.json", summary)
        write_json(
            run_dir / "resolved_config.json",
            {
                "requested_expert_limit": expert_limit,
                "execution": "skipped_by_validation_stop_rule",
                "test_opened": False,
            },
        )
        write_json(
            run_dir / "provenance.json",
            {
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA,
                "geometry_cache_sha256": metadata["array_sha256"],
                "weights_opened": False,
                "test_opened": False,
            },
        )
        (run_dir / "STATUS.md").write_text(
            "# SVD generator screen status\n\n"
            "NOT EVALUATED — the predetermined validation basis-expansion stop "
            "rule was not met. No residual weights were opened and no SVD was "
            "computed in this stage.\n",
            encoding="utf-8",
        )
        (run_dir / "REPORT.md").write_text(
            "# Genuine two-sided SVD generator screen\n\n"
            "The per-expert SVD subset was deliberately not run. No rank<=32 "
            "basis improved nominal token clearance over rank 0 or reduced the "
            "median bound by 2x, so the predetermined expansion rule failed. "
            "This row is not a measurement; test remained closed.\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    train_frequency: dict[int, int] = {}
    validation_experts: set[int] = set()
    for occurrence in metadata["occurrences"]:
        expert = int(occurrence["expert"])
        if occurrence["split"] == "train":
            train_frequency[expert] = train_frequency.get(expert, 0) + 1
        elif occurrence["split"] == "validation":
            validation_experts.add(expert)
    frequent = [
        expert
        for expert, _count in sorted(
            train_frequency.items(), key=lambda item: (-item[1], item[0])
        )
        if expert in validation_experts
    ]
    rng = np.random.default_rng(RANDOM_SEED)
    remaining = sorted(validation_experts - set(frequent[: min(16, len(frequent))]))
    random_order = list(np.asarray(remaining, dtype=np.int64))
    rng.shuffle(random_order)
    prescribed = list(dict.fromkeys(frequent[:16] + [int(value) for value in random_order[:16]]))
    selected_experts = prescribed[:expert_limit]
    by_expert: dict[int, list[int]] = {}
    for occurrence in metadata["occurrences"]:
        if occurrence["split"] == "validation" and int(occurrence["expert"]) in selected_experts:
            by_expert.setdefault(int(occurrence["expert"]), []).append(
                int(occurrence["occurrence_index"])
            )
    rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    storage_rows: list[dict[str, Any]] = []
    with _source_imports(source)["ModelFinalHead"].open(model_path) as model:
        for expert in selected_experts:
            expert_started = time.perf_counter()
            _base, residual = model.experts.base_and_residual(
                39, expert, "down", "high2_centered"
            )
            u, singular, vt = np.linalg.svd(residual, full_matrices=False)
            factor_path = run_dir / "checkpoints" / f"expert_{expert:03d}_svd.npz"
            temporary = factor_path.with_suffix(".tmp.npz")
            np.savez(
                temporary,
                u=np.asarray(u, dtype=np.float32),
                singular=np.asarray(singular, dtype=np.float32),
                vt=np.asarray(vt, dtype=np.float32),
            )
            os.replace(temporary, factor_path)
            reconstruction_error = float(
                np.linalg.norm(residual - (u * singular) @ vt, ord="fro")
            )
            storage_rows.append(
                {
                    **_common(
                        run_id="svd_generator_screen_20260730",
                        split="validation",
                        pair=None,
                        method="per_expert_two_sided_svd_storage",
                        evidence_grade="nominal_affine_geometry",
                        expert=expert,
                        status="oracle_factor_storage",
                    ),
                    "u_bytes_float32": u.size * 4,
                    "sigma_bytes_float32": singular.size * 4,
                    "v_bytes_float32": vt.size * 4,
                    "factor_bytes_float32": (u.size + singular.size + vt.size) * 4,
                    "direct_residual_bytes_float32": residual.size * 4,
                    "storage_over_direct_residual": (u.size + singular.size + vt.size)
                    / residual.size,
                }
            )
            for index in by_expert.get(expert, []):
                occurrence = metadata["occurrences"][index]
                pair = metadata["pairs"][int(occurrence["pair_index"])]
                x = arrays["x"][index]
                a = arrays["a"][index]
                ua = u.T @ a
                vx = vt @ x
                components = singular * ua * vx
                exact = float(arrays["exact_scalar"][index])
                for generator_count in (0, 4, 8, 16, 32, 64):
                    centre = float(math.fsum(components[:generator_count]))
                    component_tail = _sum_up(abs(float(value)) for value in components[generator_count:])
                    if generator_count >= singular.size:
                        spectral_tail = 0.0
                    else:
                        spectral_tail = _product_up(
                            _product_up(
                                _up(float(singular[generator_count])),
                                _l2(ua[generator_count:]),
                            ),
                            _l2(vx[generator_count:]),
                        )
                    residual_exact = exact - centre
                    tolerance = 256.0 * np.finfo(np.float64).eps * max(
                        abs(exact), abs(centre), component_tail, spectral_tail, 1.0
                    )
                    contained_component = abs(residual_exact) <= component_tail + tolerance
                    contained_spectral = abs(residual_exact) <= spectral_tail + tolerance
                    row = {
                        **_common(
                            run_id="svd_generator_screen_20260730",
                            split="validation",
                            pair=pair,
                            method="per_expert_two_sided_svd",
                            evidence_grade="nominal_affine_geometry",
                            generator_count=generator_count,
                            expert=expert,
                            status="oracle_per_expert_svd",
                        ),
                        "signed_generator_centre": centre,
                        "exact_scalar": exact,
                        "exact_tail_scalar": residual_exact,
                        "spectral_tail_bound": spectral_tail,
                        "component_tail_bound": component_tail,
                        "spectral_contained": contained_spectral,
                        "component_contained": contained_component,
                        "reconstruction_frobenius_error": reconstruction_error,
                        "component_order": "descending_singular_value",
                    }
                    rows.append(row)
                    audits.append(
                        {
                            **_common(
                                run_id="svd_generator_screen_20260730",
                                split="validation",
                                pair=pair,
                                method="svd_tail_containment",
                                evidence_grade="nominal_affine_geometry",
                                generator_count=generator_count,
                                expert=expert,
                            ),
                            "check": "exact_tail_in_spectral_and_component_bounds",
                            "passed": contained_spectral and contained_component,
                            "exact_tail_abs": abs(residual_exact),
                            "spectral_bound": spectral_tail,
                            "component_bound": component_tail,
                        }
                    )
            write_json(
                run_dir / "checkpoints" / f"expert_{expert:03d}.json",
                {
                    "expert": expert,
                    "factor_sha256": sha256_file(factor_path),
                    "reconstruction_frobenius_error": reconstruction_error,
                    "elapsed_seconds": time.perf_counter() - expert_started,
                },
            )
    failures = sum(not bool(row["passed"]) for row in audits)
    hashes = {
        "svd_generator_results.csv": write_csv(tables / "svd_generator_results.csv", rows),
        "singular_block_results.csv": write_csv(tables / "singular_block_results.csv", rows),
        "signed_component_refinement.csv": write_csv(
            tables / "signed_component_refinement.csv", rows
        ),
        "storage_accounting.csv": write_csv(tables / "storage_accounting.csv", storage_rows),
        "soundness_audit.csv": write_csv(tables / "soundness_audit.csv", audits),
    }
    summary = {
        "run_id": "svd_generator_screen_20260730",
        "status": (
            "complete_prescribed_subset"
            if expert_limit >= len(prescribed)
            else "complete_bounded_subset"
        )
        if failures == 0
        else "blocked_soundness_failure",
        "evidence_grade": "nominal_affine_geometry",
        "grade_c_certificate_claim": False,
        "test_opened": False,
        "prescribed_expert_subset": prescribed,
        "evaluated_experts": selected_experts,
        "expert_limit": expert_limit,
        "prescribed_subset_complete": len(selected_experts) == len(prescribed),
        "containment_failures": failures,
        "elapsed_seconds": time.perf_counter() - started,
        "table_hashes": hashes,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "resolved_config.json", {
        "prescribed_experts": prescribed,
        "evaluated_experts": selected_experts,
        "generator_counts": [0, 4, 8, 16, 32, 64],
        "coefficient_precision": "exact_float64",
        "test_opened": False,
    })
    write_json(run_dir / "provenance.json", {
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "geometry_cache_sha256": metadata["array_sha256"],
        "test_opened": False,
    })
    status_note = (
        "The complete prescribed 16-frequent + 16-random set was evaluated."
        if len(selected_experts) == len(prescribed)
        else f"Bounded subset {len(selected_experts)}/{len(prescribed)}; resume with "
        f"`--svd-expert-limit {len(prescribed)}` to complete."
    )
    (run_dir / "STATUS.md").write_text(
        "# SVD generator screen status\n\n"
        + ("COMPLETE\n\n" if failures == 0 else f"BLOCKED: {failures} containment failures\n\n")
        + status_note
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Genuine two-sided SVD generator screen\n\n"
        "Grade B2 oracle geometry only; per-expert factor storage is counted and "
        "no Grade-C claim is made.\n\n"
        + status_note
        + f" Containment failures: {failures}. Test was not opened.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))
    return 0 if failures == 0 else 2


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--work-dir", required=True)
    result.add_argument("--source-dir", required=True)
    result.add_argument("--model", required=True)
    result.add_argument(
        "--stage", choices=("basis", "blockwise", "svd", "affine"), required=True
    )
    result.add_argument("--force-cache", action="store_true")
    result.add_argument("--svd-expert-limit", type=int, default=4)
    result.add_argument("--affine-grid", choices=("representative", "full"), default="representative")
    return result


def main() -> int:
    args = parser().parse_args()
    work = Path(args.work_dir).resolve()
    source = Path(args.source_dir).resolve()
    model = Path(args.model).resolve()
    if work == source or source in work.parents:
        raise RuntimeError("WORK_DIR must be separate from immutable SOURCE_DIR")
    if not work.is_dir() or not source.is_dir() or not model.is_file():
        raise FileNotFoundError("required work/source/model path is absent")
    _configure_safe_bounds(source, work)
    if args.stage == "basis":
        return run_basis(work, source, model, force_cache=args.force_cache)
    if args.stage == "blockwise":
        return run_blockwise(work)
    if args.stage == "svd":
        if args.svd_expert_limit <= 0:
            raise ValueError("--svd-expert-limit must be positive")
        return run_svd(
            work, source, model, expert_limit=args.svd_expert_limit
        )
    return run_affine(work, source, model, grid=args.affine_grid)


if __name__ == "__main__":
    raise SystemExit(main())

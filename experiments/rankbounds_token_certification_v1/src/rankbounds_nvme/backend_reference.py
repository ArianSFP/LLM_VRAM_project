"""Out-of-core comparison of captured calibration tensors to exact Q8_0.

This module is deliberately separate from sealing efficacy evaluation.  It
checks that a scientific ``calibration_full`` trace has the expected
projection semantics and measures the observed difference between the
captured backend and two explicitly labelled NumPy reference paths:

``float64_reference``
    Q8_0 values are dequantized exactly into float64 row chunks and multiplied
    by the genuine captured input in float64.

``float32_reference``
    The same source-derived row chunk and input are rounded to float32 before
    the matrix-vector product.

Only one expert projection is mmap-backed at a time, and only ``row_chunk_size``
dequantized rows are resident.  The observed differences produced here are
empirical backend comparisons; they are never a proven arithmetic envelope.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import heapq
import io
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .backend_compare import ulp_distances
from .q8_store import Q8ExpertSlice, Q8Store
from .trace_v2 import (
    AUTHORITATIVE_MODEL_SHA256,
    TRACE_FORMAT,
    TraceDataset,
    TraceValidation,
    sha256_file,
)


BACKEND_REFERENCE_FORMAT = "rankbounds-backend-reference-comparison-v1"
EVIDENCE_GRADE = "empirical_capture_backend"

COMPARISON_FIELDS: tuple[str, ...] = (
    "scope",
    "evidence_grade",
    "empirical_max_is_proven_bound",
    "model_sha256",
    "trace_manifest_sha256",
    "trace_manifest",
    "sample_id",
    "sequence_id",
    "token_position",
    "context_length",
    "prompt_domain",
    "layer",
    "selected_slot",
    "expert",
    "projection",
    "comparison",
    "computed_dtype",
    "comparison_dtype",
    "values",
    "exact_matches",
    "exact_match_fraction",
    "mean_abs_difference",
    "abs_p50",
    "abs_p90",
    "abs_p99",
    "max_abs_difference",
    "mean_relative_difference",
    "max_relative_difference",
    "ulp_p50",
    "ulp_p90",
    "ulp_p99",
    "max_ulp",
)

HARD_CASE_FIELDS: tuple[str, ...] = (
    "hard_case_rank",
    "evidence_grade",
    "empirical_max_is_proven_bound",
    "model_sha256",
    "trace_manifest_sha256",
    "trace_manifest",
    "sample_id",
    "sequence_id",
    "token_position",
    "context_length",
    "prompt_domain",
    "layer",
    "selected_slot",
    "expert",
    "projection",
    "comparison",
    "row_index",
    "computed_dtype",
    "comparison_dtype",
    "computed_value",
    "reference_value",
    "absolute_difference",
    "relative_difference",
    "ulp_distance",
)


@dataclass(frozen=True, slots=True)
class BackendReferenceArtifacts:
    """Paths and high-level counts from a completed comparison."""

    comparison_csv: Path
    summary_json: Path
    hard_cases_csv: Path
    model_sha256: str
    trace_manifest_sha256s: tuple[str, ...]
    records: int
    projection_loads: int
    values_compared: int
    semantic_checks: int


@dataclass(slots=True)
class _AggregateMetrics:
    values: int = 0
    exact_matches: int = 0
    abs_sum: float = 0.0
    max_abs: float = 0.0
    relative_sum: float = 0.0
    max_relative: float = 0.0
    ulp_sum: int = 0
    max_ulp: int = 0

    def add(
        self,
        *,
        exact: np.ndarray,
        absolute: np.ndarray,
        relative: np.ndarray,
        ulps: np.ndarray,
    ) -> None:
        count = int(absolute.size)
        self.values += count
        self.exact_matches += int(np.count_nonzero(exact))
        self.abs_sum += float(np.sum(absolute, dtype=np.float64))
        self.max_abs = max(
            self.max_abs, float(np.max(absolute, initial=0.0))
        )
        self.relative_sum += float(np.sum(relative, dtype=np.float64))
        self.max_relative = max(
            self.max_relative, float(np.max(relative, initial=0.0))
        )
        self.ulp_sum += sum(int(value) for value in ulps.flat)
        self.max_ulp = max(
            self.max_ulp,
            max((int(value) for value in ulps.flat), default=0),
        )

    def row(self) -> dict[str, object]:
        divisor = self.values if self.values else 1
        return {
            "values": self.values,
            "exact_matches": self.exact_matches,
            "exact_match_fraction": (
                self.exact_matches / self.values if self.values else 1.0
            ),
            "mean_abs_difference": self.abs_sum / divisor,
            "abs_p50": None,
            "abs_p90": None,
            "abs_p99": None,
            "max_abs_difference": self.max_abs,
            "mean_relative_difference": self.relative_sum / divisor,
            "max_relative_difference": self.max_relative,
            "ulp_p50": None,
            "ulp_p90": None,
            "ulp_p99": None,
            "max_ulp": self.max_ulp,
            "mean_ulp": self.ulp_sum / divisor,
        }


@dataclass(slots=True)
class _Resources:
    model_hash_logical_bytes: int = 0
    trace_manifest_bytes: int = 0
    trace_shard_storage_bytes: int = 0
    trace_arrays_logical_bytes: int = 0
    q8_projection_loads: int = 0
    q8_encoded_bytes_requested: int = 0
    q8_weights_decoded: int = 0
    maximum_decoded_chunk_bytes: int = 0
    maximum_projection_encoded_bytes: int = 0
    maximum_simultaneously_open_projection_mmaps: int = 0
    _open_projection_mmaps: int = 0

    def projection_opened(self, *, encoded_bytes: int) -> None:
        self._open_projection_mmaps += 1
        self.maximum_simultaneously_open_projection_mmaps = max(
            self.maximum_simultaneously_open_projection_mmaps,
            self._open_projection_mmaps,
        )
        if self._open_projection_mmaps > 1:
            raise RuntimeError(
                "bounded-memory invariant violated: multiple projections open"
            )
        self.q8_projection_loads += 1
        self.q8_encoded_bytes_requested += int(encoded_bytes)
        self.maximum_projection_encoded_bytes = max(
            self.maximum_projection_encoded_bytes, int(encoded_bytes)
        )

    def projection_closed(self) -> None:
        self._open_projection_mmaps -= 1
        if self._open_projection_mmaps < 0:  # pragma: no cover - invariant
            raise RuntimeError("projection mmap accounting underflow")


def _text(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="strict")
    return str(value)


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _normal_path(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(str(Path(path).resolve(strict=True)))


def _stable_silu(values: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    source = np.asarray(values, dtype=dtype)
    result = np.empty_like(source)
    positive = source >= 0
    positive_values = source[positive]
    negative_values = source[~positive]
    result[positive] = positive_values / (
        np.asarray(1.0, dtype=dtype) + np.exp(-positive_values)
    )
    exponential = np.exp(negative_values)
    result[~positive] = negative_values * exponential / (
        np.asarray(1.0, dtype=dtype) + exponential
    )
    if not np.all(np.isfinite(result)):
        raise ValueError("nonfinite value produced by the SwiGLU reference")
    return result


def _project_chunked(
    view: Q8ExpertSlice,
    activation: np.ndarray,
    *,
    row_chunk_size: int,
    resources: _Resources,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float64 and float32 reference products in bounded row chunks."""

    source = np.asarray(activation)
    if source.shape != (view.input_size,):
        raise ValueError(
            f"activation shape {source.shape} does not match projection input "
            f"{view.input_size}"
        )
    if source.dtype.kind != "f" or not np.all(np.isfinite(source)):
        raise ValueError("projection activation must be finite floating point")

    x64 = source.astype(np.float64, copy=False)
    x32 = source.astype(np.float32, copy=False)
    result64 = np.empty(view.output_size, dtype=np.float64)
    result32 = np.empty(view.output_size, dtype=np.float32)
    for start in range(0, view.output_size, row_chunk_size):
        stop = min(start + row_chunk_size, view.output_size)
        matrix64 = view.dequantize_rows(start, stop, dtype=np.float64)
        matrix32 = matrix64.astype(np.float32)
        decoded_bytes = int(matrix64.nbytes + matrix32.nbytes)
        resources.maximum_decoded_chunk_bytes = max(
            resources.maximum_decoded_chunk_bytes, decoded_bytes
        )
        resources.q8_weights_decoded += int(matrix64.size)
        result64[start:stop] = matrix64 @ x64
        result32[start:stop] = matrix32 @ x32
    if not np.all(np.isfinite(result64)) or not np.all(np.isfinite(result32)):
        raise ValueError("nonfinite value produced by Q8_0 reference matvec")
    return result64, result32


def _bitwise_equal(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(left)
    b = np.ascontiguousarray(right)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("bitwise comparison requires equal shape and dtype")
    bytes_per_value = a.dtype.itemsize
    return np.all(
        a.view(np.uint8).reshape(a.shape + (bytes_per_value,))
        == b.view(np.uint8).reshape(b.shape + (bytes_per_value,)),
        axis=-1,
    )


def _comparison_arrays(
    computed: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    expected = np.asarray(reference)
    predicted = np.asarray(computed)
    if expected.shape != predicted.shape:
        raise ValueError(
            f"comparison shape mismatch: {predicted.shape} != {expected.shape}"
        )
    if expected.dtype not in (np.float16, np.float32, np.float64):
        raise ValueError("captured/reference comparison dtype is unsupported")
    if not np.all(np.isfinite(expected)) or not np.all(np.isfinite(predicted)):
        raise ValueError("comparison arrays must be finite")
    rounded = predicted.astype(expected.dtype)
    if not np.all(np.isfinite(rounded)):
        raise ValueError("reference rounding produced a nonfinite value")
    exact = _bitwise_equal(rounded, expected)
    absolute = np.abs(
        predicted.astype(np.float64) - expected.astype(np.float64)
    )
    denominator = np.maximum(
        np.abs(expected.astype(np.float64)), np.finfo(np.float64).tiny
    )
    relative = absolute / denominator
    ulps = ulp_distances(rounded, expected)
    if (
        not np.all(np.isfinite(absolute))
        or not np.all(np.isfinite(relative))
        or not np.all(np.isfinite(ulps))
    ):
        raise ValueError("comparison produced a nonfinite metric")
    return rounded, exact, absolute, relative, ulps


def _metric_values(
    *,
    computed: np.ndarray,
    reference: np.ndarray,
) -> tuple[dict[str, object], tuple[np.ndarray, ...]]:
    rounded, exact, absolute, relative, ulps = _comparison_arrays(
        computed, reference
    )
    values = int(absolute.size)
    metrics: dict[str, object] = {
        "computed_dtype": np.asarray(computed).dtype.str,
        "comparison_dtype": np.asarray(reference).dtype.str,
        "values": values,
        "exact_matches": int(np.count_nonzero(exact)),
        "exact_match_fraction": (
            float(np.mean(exact)) if values else 1.0
        ),
        "mean_abs_difference": (
            float(np.mean(absolute, dtype=np.float64)) if values else 0.0
        ),
        "abs_p50": float(np.percentile(absolute, 50)) if values else 0.0,
        "abs_p90": float(np.percentile(absolute, 90)) if values else 0.0,
        "abs_p99": float(np.percentile(absolute, 99)) if values else 0.0,
        "max_abs_difference": float(np.max(absolute, initial=0.0)),
        "mean_relative_difference": (
            float(np.mean(relative, dtype=np.float64)) if values else 0.0
        ),
        "max_relative_difference": float(
            np.max(relative, initial=0.0)
        ),
        "ulp_p50": float(np.percentile(ulps, 50)) if values else 0.0,
        "ulp_p90": float(np.percentile(ulps, 90)) if values else 0.0,
        "ulp_p99": float(np.percentile(ulps, 99)) if values else 0.0,
        "max_ulp": max((int(value) for value in ulps.flat), default=0),
    }
    return metrics, (rounded, exact, absolute, relative, ulps)


def _metadata(
    *,
    model_sha256: str,
    manifest_path: Path,
    manifest_sha256: str,
    arrays: Mapping[str, np.ndarray],
    row: int,
    projection: str,
    comparison: str,
    selected_slot: int | None,
    expert: int | None,
) -> dict[str, object]:
    return {
        "evidence_grade": EVIDENCE_GRADE,
        "empirical_max_is_proven_bound": False,
        "model_sha256": model_sha256,
        "trace_manifest_sha256": manifest_sha256,
        "trace_manifest": str(manifest_path),
        "sample_id": _text(arrays["sample_id"][row]),
        "sequence_id": _text(arrays["sequence_id"][row]),
        "token_position": int(arrays["token_position"][row]),
        "context_length": int(arrays["context_length"][row]),
        "prompt_domain": _text(arrays["prompt_domain"][row]),
        "layer": int(arrays["layer"][row]),
        "selected_slot": selected_slot,
        "expert": expert,
        "projection": projection,
        "comparison": comparison,
    }


def _hard_case(
    *,
    metadata: Mapping[str, object],
    computed: np.ndarray,
    reference: np.ndarray,
    metrics_arrays: tuple[np.ndarray, ...],
) -> dict[str, object]:
    rounded, _exact, absolute, relative, ulps = metrics_arrays
    flat_index = int(np.argmax(absolute))
    source = np.asarray(computed).reshape(-1)
    target = np.asarray(reference).reshape(-1)
    return {
        **metadata,
        "row_index": flat_index,
        "computed_dtype": source.dtype.str,
        "comparison_dtype": target.dtype.str,
        "computed_value": float(source[flat_index]),
        "reference_value": float(target[flat_index]),
        "rounded_computed_value": float(rounded.reshape(-1)[flat_index]),
        "absolute_difference": float(absolute.reshape(-1)[flat_index]),
        "relative_difference": float(relative.reshape(-1)[flat_index]),
        "ulp_distance": int(ulps.reshape(-1)[flat_index]),
    }


def _write_new_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"scientific output already exists: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"scientific output already exists: {path}")
        os.rename(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _csv_bytes(
    rows: Iterable[Mapping[str, object]], fields: Sequence[str]
) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=tuple(fields),
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue().encode("utf-8")


def _model_geometry(store: Q8Store) -> tuple[
    dict[str, int], dict[tuple[int, str], Any]
]:
    routed = store.routed_tensors()
    lookup = {(item.layer, item.projection): item for item in routed}
    first = routed[0]
    geometry = {
        "layers": max(item.layer for item in routed) + 1,
        "experts": first.expert_count,
        "hidden_size": (
            first.input_size
            if first.projection in {"gate", "up"}
            else first.output_size
        ),
        "expert_size": (
            first.output_size
            if first.projection in {"gate", "up"}
            else first.input_size
        ),
    }
    return geometry, lookup


def compare_calibration_references(
    model_path: str | os.PathLike[str],
    manifest_paths: (
        str
        | os.PathLike[str]
        | Sequence[str | os.PathLike[str]]
    ),
    output_directory: str | os.PathLike[str],
    *,
    expected_model_sha256: str = AUTHORITATIVE_MODEL_SHA256,
    require_complete_layers: bool = True,
    row_chunk_size: int = 64,
    hard_case_limit: int = 128,
) -> BackendReferenceArtifacts:
    """Compare one or more validated calibration traces to source Q8_0.

    The default expected hash is the authoritative Qwen model hash.  Tests may
    pass the hash of an explicitly synthetic GGUF fixture.  Output files are
    write-once and are created only after all validation and comparisons have
    completed successfully.
    """

    if isinstance(manifest_paths, (str, os.PathLike)):
        manifest_inputs = (manifest_paths,)
    else:
        manifest_inputs = tuple(manifest_paths)
    if not manifest_inputs:
        raise ValueError("at least one calibration manifest is required")
    if isinstance(row_chunk_size, bool) or row_chunk_size <= 0:
        raise ValueError("row_chunk_size must be a positive integer")
    if isinstance(hard_case_limit, bool) or hard_case_limit <= 0:
        raise ValueError("hard_case_limit must be a positive integer")

    model = Path(model_path).resolve(strict=True)
    if not model.is_file():
        raise ValueError("model path must name a regular file")
    expected_hash = str(expected_model_sha256).lower()
    if len(expected_hash) != 64 or any(
        character not in "0123456789abcdef" for character in expected_hash
    ):
        raise ValueError("expected_model_sha256 is not a lowercase SHA-256")
    resources = _Resources(model_hash_logical_bytes=model.stat().st_size)
    started = time.perf_counter()
    actual_model_sha256 = sha256_file(model)
    if actual_model_sha256 != expected_hash:
        raise ValueError(
            "authoritative model SHA-256 mismatch: "
            f"{actual_model_sha256} != {expected_hash}"
        )

    store = Q8Store(model)
    model_geometry, routed_lookup = _model_geometry(store)
    datasets: list[
        tuple[Path, str, TraceDataset, TraceValidation]
    ] = []
    semantic_signature: str | None = None
    backend_signature: str | None = None
    normalized_model_path = _normal_path(model)
    trace_manifest_hashes: list[str] = []
    total_records = 0
    seen_record_keys: set[tuple[str, int, int]] = set()

    for manifest_input in manifest_inputs:
        manifest_path = Path(manifest_input).resolve(strict=True)
        manifest_sha256 = sha256_file(manifest_path)
        trace_manifest_hashes.append(manifest_sha256)
        resources.trace_manifest_bytes += manifest_path.stat().st_size
        dataset = TraceDataset.open(
            manifest_path,
            expected_model_sha256=actual_model_sha256,
            expected_geometry=model_geometry,
            allow_legacy_v1=False,
        )
        if dataset.manifest.source_format != TRACE_FORMAT:
            raise ValueError("backend reference requires trace v2")
        if dataset.manifest.capture_mode != "calibration_full":
            raise ValueError(
                "backend reference requires calibration_full traces"
            )
        if _normal_path(dataset.manifest.model_path) != normalized_model_path:
            raise ValueError(
                "trace model path does not identify the supplied GGUF"
            )
        validation = dataset.validate(
            require_complete_layers=require_complete_layers,
            require_callback_equivalence=True,
        )
        total_records += validation.records
        for shard in dataset.manifest.shards:
            resources.trace_shard_storage_bytes += shard.path.stat().st_size

        current_semantics = _canonical_json(dict(dataset.manifest.semantics))
        current_backend = _canonical_json(
            {
                key: dataset.manifest.backend[key]
                for key in (
                    "llama_cpp_commit",
                    "build_flags",
                    "cpu_backend",
                    "gpu_backend",
                    "kernel_or_operation_identifiers",
                    "graph_tensor_names",
                )
            }
        )
        if semantic_signature is None:
            semantic_signature = current_semantics
            backend_signature = current_backend
        elif (
            current_semantics != semantic_signature
            or current_backend != backend_signature
        ):
            raise ValueError(
                "calibration manifests have incompatible backend semantics"
            )
        datasets.append(
            (manifest_path, manifest_sha256, dataset, validation)
        )

    detail_rows: list[dict[str, object]] = []
    aggregates: dict[tuple[str, str], _AggregateMetrics] = {}
    global_projection: dict[str, _AggregateMetrics] = {}
    global_all: dict[str, _AggregateMetrics] = {}
    hard_heap: list[tuple[float, int, dict[str, object]]] = []
    hard_counter = 0
    semantic_checks = 0

    def record_comparison(
        *,
        metadata: dict[str, object],
        computed: np.ndarray,
        reference: np.ndarray,
    ) -> None:
        nonlocal hard_counter
        metrics, metric_arrays = _metric_values(
            computed=computed, reference=reference
        )
        detail_rows.append({"scope": "occurrence", **metadata, **metrics})
        projection = str(metadata["projection"])
        comparison = str(metadata["comparison"])
        aggregate = aggregates.setdefault(
            (projection, comparison), _AggregateMetrics()
        )
        aggregate.add(
            exact=metric_arrays[1],
            absolute=metric_arrays[2],
            relative=metric_arrays[3],
            ulps=metric_arrays[4],
        )
        all_aggregate = global_all.setdefault(
            comparison, _AggregateMetrics()
        )
        all_aggregate.add(
            exact=metric_arrays[1],
            absolute=metric_arrays[2],
            relative=metric_arrays[3],
            ulps=metric_arrays[4],
        )
        if projection in {"gate", "up", "down"}:
            projection_aggregate = global_projection.setdefault(
                comparison, _AggregateMetrics()
            )
            projection_aggregate.add(
                exact=metric_arrays[1],
                absolute=metric_arrays[2],
                relative=metric_arrays[3],
                ulps=metric_arrays[4],
            )

        hard = _hard_case(
            metadata=metadata,
            computed=computed,
            reference=reference,
            metrics_arrays=metric_arrays,
        )
        hard_counter += 1
        candidate = (
            float(hard["absolute_difference"]),
            hard_counter,
            hard,
        )
        if len(hard_heap) < hard_case_limit:
            heapq.heappush(hard_heap, candidate)
        elif candidate[0] > hard_heap[0][0]:
            heapq.heapreplace(hard_heap, candidate)

    for manifest_path, manifest_sha256, dataset, _validation in datasets:
        target_dtype = np.dtype(
            dataset.manifest.semantics["target_output_dtype"]
        )
        for arrays in dataset.iter_shards():
            resources.trace_arrays_logical_bytes += sum(
                int(array.nbytes) for array in arrays.values()
            )
            records = int(arrays["layer"].shape[0])
            for row in range(records):
                sequence_id = _text(arrays["sequence_id"][row])
                token_position = int(arrays["token_position"][row])
                layer = int(arrays["layer"][row])
                record_key = (sequence_id, token_position, layer)
                if record_key in seen_record_keys:
                    raise ValueError(
                        "duplicate sequence/token/layer key across manifests: "
                        f"{record_key}"
                    )
                seen_record_keys.add(record_key)

                for reference_name in (
                    "gate_reference",
                    "up_reference",
                    "down_reference",
                    "aggregate_reference",
                ):
                    if arrays[reference_name].dtype != target_dtype:
                        raise ValueError(
                            f"{reference_name} dtype does not equal declared "
                            "target_output_dtype"
                        )
                x_down = np.asarray(arrays["x_down"][row])
                swiglu = np.asarray(arrays["swiglu_reference"][row])
                if x_down.dtype != swiglu.dtype or not np.array_equal(
                    x_down, swiglu
                ):
                    raise ValueError(
                        "semantic mismatch: captured x_down is not exactly "
                        "the captured swiglu_reference"
                    )
                semantic_checks += int(x_down.size)

                x_gu = np.asarray(arrays["x_gu"][row])
                selected = np.asarray(arrays["selected_experts"][row])
                weights = np.asarray(arrays["routing_weights"][row])
                active = int(selected.size)
                hidden_size = model_geometry["hidden_size"]
                aggregate64 = np.zeros(hidden_size, dtype=np.float64)
                aggregate32 = np.zeros(hidden_size, dtype=np.float32)
                captured_down_aggregate64 = np.zeros(
                    hidden_size, dtype=np.float64
                )
                captured_down_aggregate32 = np.zeros(
                    hidden_size, dtype=np.float32
                )

                for slot in range(active):
                    expert = int(selected[slot])
                    weight64 = np.float64(weights[slot])
                    weight32 = np.float32(weights[slot])
                    gate64: np.ndarray | None = None
                    gate32: np.ndarray | None = None
                    up64: np.ndarray | None = None
                    up32: np.ndarray | None = None

                    for projection in ("gate", "up", "down"):
                        routed = routed_lookup.get((layer, projection))
                        if routed is None:
                            raise ValueError(
                                f"model has no routed {projection} at layer "
                                f"{layer}"
                            )
                        activation = (
                            x_gu if projection in {"gate", "up"}
                            else x_down[slot]
                        )
                        captured = np.asarray(
                            arrays[f"{projection}_reference"][row, slot]
                        )
                        with store.expert(routed, expert) as view:
                            resources.projection_opened(
                                encoded_bytes=view.expert_nbytes
                            )
                            try:
                                reference64, reference32 = _project_chunked(
                                    view,
                                    activation,
                                    row_chunk_size=row_chunk_size,
                                    resources=resources,
                                )
                            finally:
                                resources.projection_closed()

                        common = {
                            "model_sha256": actual_model_sha256,
                            "manifest_path": manifest_path,
                            "manifest_sha256": manifest_sha256,
                            "arrays": arrays,
                            "row": row,
                            "projection": projection,
                            "selected_slot": slot,
                            "expert": expert,
                        }
                        record_comparison(
                            metadata=_metadata(
                                comparison=(
                                    "float64_reference_vs_captured_backend"
                                ),
                                **common,
                            ),
                            computed=reference64,
                            reference=captured,
                        )
                        record_comparison(
                            metadata=_metadata(
                                comparison=(
                                    "float32_reference_vs_captured_backend"
                                ),
                                **common,
                            ),
                            computed=reference32,
                            reference=captured,
                        )
                        record_comparison(
                            metadata=_metadata(
                                comparison=(
                                    "float32_sensitivity_vs_float64_reference"
                                ),
                                **common,
                            ),
                            computed=reference32,
                            reference=reference64.astype(np.float32),
                        )

                        if projection == "gate":
                            gate64, gate32 = reference64, reference32
                        elif projection == "up":
                            up64, up32 = reference64, reference32
                        else:
                            aggregate64 += weight64 * reference64
                            aggregate32 += weight32 * reference32
                            captured_down = np.asarray(
                                arrays["down_reference"][row, slot]
                            )
                            captured_down_aggregate64 += (
                                weight64
                                * captured_down.astype(np.float64, copy=False)
                            )
                            captured_down_aggregate32 += (
                                weight32
                                * captured_down.astype(np.float32, copy=False)
                            )

                    assert gate64 is not None and gate32 is not None
                    assert up64 is not None and up32 is not None
                    swiglu64 = _stable_silu(
                        gate64, np.dtype(np.float64)
                    ) * up64
                    swiglu32 = _stable_silu(
                        gate32, np.dtype(np.float32)
                    ) * up32
                    captured_swiglu = np.asarray(
                        arrays["swiglu_reference"][row, slot]
                    )
                    swiglu_common = {
                        "model_sha256": actual_model_sha256,
                        "manifest_path": manifest_path,
                        "manifest_sha256": manifest_sha256,
                        "arrays": arrays,
                        "row": row,
                        "projection": "swiglu",
                        "selected_slot": slot,
                        "expert": expert,
                    }
                    record_comparison(
                        metadata=_metadata(
                            comparison=(
                                "float64_formula_vs_captured_swiglu"
                            ),
                            **swiglu_common,
                        ),
                        computed=swiglu64,
                        reference=captured_swiglu,
                    )
                    record_comparison(
                        metadata=_metadata(
                            comparison=(
                                "float32_formula_vs_captured_swiglu"
                            ),
                            **swiglu_common,
                        ),
                        computed=swiglu32,
                        reference=captured_swiglu,
                    )
                    record_comparison(
                        metadata=_metadata(
                            comparison=(
                                "float32_formula_sensitivity_vs_float64"
                            ),
                            **swiglu_common,
                        ),
                        computed=swiglu32,
                        reference=swiglu64.astype(np.float32),
                    )

                captured_aggregate = np.asarray(
                    arrays["aggregate_reference"][row]
                )
                aggregate_common = {
                    "model_sha256": actual_model_sha256,
                    "manifest_path": manifest_path,
                    "manifest_sha256": manifest_sha256,
                    "arrays": arrays,
                    "row": row,
                    "selected_slot": None,
                    "expert": None,
                }
                for projection, comparison, computed in (
                    (
                        "down_aggregate",
                        "float64_reference_vs_captured_backend",
                        aggregate64,
                    ),
                    (
                        "down_aggregate",
                        "float32_reference_vs_captured_backend",
                        aggregate32,
                    ),
                    (
                        "down_aggregate",
                        "float32_sensitivity_vs_float64_reference",
                        aggregate32,
                    ),
                    (
                        "down_reduction",
                        "captured_down_float64_ordered_reduction",
                        captured_down_aggregate64,
                    ),
                    (
                        "down_reduction",
                        "captured_down_float32_ordered_reduction",
                        captured_down_aggregate32,
                    ),
                ):
                    reference = (
                        aggregate64.astype(np.float32)
                        if comparison
                        == "float32_sensitivity_vs_float64_reference"
                        else captured_aggregate
                    )
                    record_comparison(
                        metadata=_metadata(
                            projection=projection,
                            comparison=comparison,
                            **aggregate_common,
                        ),
                        computed=computed,
                        reference=reference,
                    )

    summary_rows: list[dict[str, object]] = []
    base_summary = {
        "evidence_grade": EVIDENCE_GRADE,
        "empirical_max_is_proven_bound": False,
        "model_sha256": actual_model_sha256,
        "trace_manifest_sha256": ";".join(trace_manifest_hashes),
        "trace_manifest": ";".join(
            str(item[0]) for item in datasets
        ),
        "sample_id": None,
        "sequence_id": None,
        "token_position": None,
        "context_length": None,
        "prompt_domain": None,
        "layer": None,
        "selected_slot": None,
        "expert": None,
    }
    for (projection, comparison), aggregate in sorted(aggregates.items()):
        summary_rows.append(
            {
                "scope": "projection_summary",
                **base_summary,
                "projection": projection,
                "comparison": comparison,
                "computed_dtype": "mixed_or_as_labelled",
                "comparison_dtype": target_dtype.str,
                **aggregate.row(),
            }
        )
    for comparison, aggregate in sorted(global_projection.items()):
        summary_rows.append(
            {
                "scope": "global_projection_summary",
                **base_summary,
                "projection": "gate+up+down",
                "comparison": comparison,
                "computed_dtype": "mixed_or_as_labelled",
                "comparison_dtype": target_dtype.str,
                **aggregate.row(),
            }
        )
    for comparison, aggregate in sorted(global_all.items()):
        summary_rows.append(
            {
                "scope": "global_all_comparisons",
                **base_summary,
                "projection": "all",
                "comparison": comparison,
                "computed_dtype": "mixed_or_as_labelled",
                "comparison_dtype": target_dtype.str,
                **aggregate.row(),
            }
        )

    hard_cases = [
        item[2]
        for item in sorted(
            hard_heap, key=lambda value: (value[0], value[1]), reverse=True
        )
    ]
    for rank, row in enumerate(hard_cases, 1):
        row["hard_case_rank"] = rank

    output = Path(output_directory).resolve()
    comparison_path = output / "backend_reference_comparison.csv"
    summary_path = output / "backend_reference_summary.json"
    hard_cases_path = output / "hard_cases" / "backend_reference_hard_cases.csv"
    for destination in (
        comparison_path,
        summary_path,
        hard_cases_path,
    ):
        if destination.exists():
            raise FileExistsError(
                f"scientific output already exists: {destination}"
            )

    values_compared = sum(
        int(row["values"])
        for row in detail_rows
    )
    resource_payload = {
        **{
            key: value
            for key, value in asdict(resources).items()
            if not key.startswith("_")
        },
        "model_open_mode": "read-only mmap",
        "full_projection_materialized": False,
        "maximum_dequantized_rows": row_chunk_size,
        "complete_routed_pool_materialized": False,
        "observed_physical_disk_read_bytes": None,
        "observed_physical_disk_read_bytes_status": (
            "not_measured_by_this_comparator"
        ),
        "trace_validation_and_evaluation_passes": 2,
        "trace_shard_authentication_logical_bytes": (
            2 * resources.trace_shard_storage_bytes
        ),
        "physical_io_caveat": (
            "mmap page reads and filesystem-cache hits are not inferred from "
            "logical requested bytes"
        ),
    }
    summary = {
        "format": BACKEND_REFERENCE_FORMAT,
        "status": "complete",
        "evidence_grade": EVIDENCE_GRADE,
        "fixture_status": (
            "authoritative_qwen"
            if actual_model_sha256 == AUTHORITATIVE_MODEL_SHA256
            else "explicit_synthetic_test_fixture"
        ),
        "model": {
            "path": str(model),
            "sha256": actual_model_sha256,
            "expected_sha256": expected_hash,
            "bytes": model.stat().st_size,
        },
        "trace_manifests": [
            {
                "path": str(path),
                "sha256": digest,
                "validation": asdict(validation),
            }
            for path, digest, _dataset, validation in datasets
        ],
        "records": total_records,
        "semantic_checks": {
            "x_down_equals_swiglu_reference_values": semantic_checks,
            "x_down_equals_swiglu_reference_status": "pass",
            "selected_expert_order_used_for_routed_aggregate": True,
            "raw_reference_dtype_matches_target_dtype": True,
            "manifest_semantics_match": True,
        },
        "reference_paths": {
            "float64_reference": (
                "source Q8_0 dequantized in float64 row chunks; genuine input "
                "widened to float64; NumPy matvec"
            ),
            "float32_reference": (
                "same source-derived row chunks and genuine input rounded to "
                "float32 before NumPy matvec"
            ),
            "swiglu_consistency": (
                "empirical silu(gate_reference)*up_reference comparison, "
                "reported separately from projection comparisons"
            ),
            "routed_aggregate": (
                "sequential selected-expert order with captured routing "
                "weights; float64 and float32 paths reported separately"
            ),
        },
        "empirical_interpretation": {
            "observed_maxima_are_proven_bounds": False,
            "proven_analytical_envelope": "not_established_by_this_comparison",
            "statement": (
                "Every maximum in these artifacts is an observed backend "
                "difference for the supplied calibration records, not a "
                "universal proven error bound."
            ),
        },
        "counts": {
            "comparison_rows": len(detail_rows),
            "summary_rows": len(summary_rows),
            "values_compared": values_compared,
            "hard_cases_retained": len(hard_cases),
            "hard_case_limit": hard_case_limit,
        },
        "projection_summaries": [
            row for row in summary_rows
            if row["scope"] == "projection_summary"
        ],
        "global_projection_summaries": [
            row for row in summary_rows
            if row["scope"] == "global_projection_summary"
        ],
        "global_all_comparison_summaries": [
            row for row in summary_rows
            if row["scope"] == "global_all_comparisons"
        ],
        "resources": resource_payload,
        "elapsed_seconds": time.perf_counter() - started,
        "timing_label": "low_memory_nvme_experiment_timing",
        "artifacts": {
            "comparison_csv": str(comparison_path),
            "hard_cases_csv": str(hard_cases_path),
        },
    }

    _write_new_atomic(
        comparison_path,
        _csv_bytes((*detail_rows, *summary_rows), COMPARISON_FIELDS),
    )
    _write_new_atomic(
        hard_cases_path,
        _csv_bytes(hard_cases, HARD_CASE_FIELDS),
    )
    _write_new_atomic(
        summary_path,
        (
            json.dumps(
                summary,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8"),
    )
    return BackendReferenceArtifacts(
        comparison_csv=comparison_path,
        summary_json=summary_path,
        hard_cases_csv=hard_cases_path,
        model_sha256=actual_model_sha256,
        trace_manifest_sha256s=tuple(trace_manifest_hashes),
        records=total_records,
        projection_loads=resources.q8_projection_loads,
        values_compared=values_compared,
        semantic_checks=semantic_checks,
    )


__all__ = [
    "BACKEND_REFERENCE_FORMAT",
    "BackendReferenceArtifacts",
    "COMPARISON_FIELDS",
    "EVIDENCE_GRADE",
    "HARD_CASE_FIELDS",
    "compare_calibration_references",
]

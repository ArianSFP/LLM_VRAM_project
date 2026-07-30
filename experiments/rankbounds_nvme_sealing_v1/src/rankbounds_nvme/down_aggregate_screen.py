"""Resumable routed-down aggregate sealing over compact trace records.

The main projection evaluator is naturally ordered by
``layer/projection/expert``.  Routed down aggregation has a different bounded
working set: one complete token-layer record and its eight selected experts.
This module therefore provides a separate post-validation screen whose atomic
checkpoint is one token-layer record.

For each record and codec, selected experts are opened sequentially in the
captured order.  :mod:`rankbounds_nvme.prepared_bounds` evaluates all requested
flat bases, ranks, and coefficient precisions while one down matrix is
resident.  Only centre/radius/mask vectors remain after that expert is closed.
The eight vectors are then passed to
:func:`rankbounds_nvme.bounds.routed_aggregate_bound` in the original routing
order and audited against an explicitly ordered float64 sum of authoritative
Q8 outputs.

Synthetic loaders exist only for workflow tests and receive a fixed
``synthetic_test_fixture_non_evidence`` label.  Genuine runs use the read-only
Q8 store and cannot substitute a custom loader.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, Callable, ContextManager, Mapping, Sequence

import numpy as np

from .accounting import account_exact_residual_rows
from .bounds import routed_aggregate_bound
from .out_of_core import GroupKey, open_q8_projection_group
from .pilot import (
    SEAL_DEFICIT_DIAGNOSTIC_ID,
    _unresolved_row_geometry,
)
from .prepared_bounds import GridPoint, prepare_projection_grid
from .q8_store import Q8Store
from .rounding import same_target_bits, target_dtype
from .study_tables import write_study_rows
from .trace_v2 import (
    AUTHORITATIVE_MODEL_SHA256,
    QWEN_GEOMETRY,
    TraceDataset,
    sha256_file,
)


CHECKPOINT_FORMAT = "rankbounds-down-aggregate-checkpoint-v1"
SUMMARY_FORMAT = "rankbounds-down-aggregate-summary-v1"
BOUND_EVALUATOR_ID = (
    "prepared_bounds_norm_identity_exact_zero_ideal_control_v4"
)
GENUINE_EVIDENCE_GRADE = "genuine_activation_nvme_screening"
SYNTHETIC_EVIDENCE_GRADE = "synthetic_test_fixture_non_evidence"
VALID_SPLITS = ("train", "validation", "test")

GroupLoader = Callable[[GroupKey], ContextManager[Any]]
GroupLoaderFactory = Callable[[str], GroupLoader]


@dataclass(frozen=True, slots=True)
class DownAggregateScreenConfig:
    model_path: Path
    compact_manifest: Path
    basis_root: Path
    output_directory: Path
    sequence_splits: Mapping[str, str]
    split: str
    codecs: tuple[str, ...]
    methods: tuple[str, ...]
    ranks: tuple[int, ...]
    coefficient_precisions: tuple[int, ...]
    target_dtype: str = "float32"
    expected_model_sha256: str = AUTHORITATIVE_MODEL_SHA256
    expected_geometry: Mapping[str, int] = MappingProxyType(QWEN_GEOMETRY)
    run_id: str = "down-aggregate-screen"
    evidence_grade: str = GENUINE_EVIDENCE_GRADE
    residual_row_alignment: int = 64
    synthetic_fixture: bool = False


@dataclass(frozen=True, slots=True, order=True)
class RecordKey:
    sequence_id: str
    token_position: int
    layer: int

    @property
    def checkpoint_key(self) -> str:
        payload = (
            f"{len(self.sequence_id)}:{self.sequence_id}:"
            f"{self.token_position}:{self.layer}"
        )
        return payload

    @property
    def filename(self) -> str:
        digest = hashlib.sha256(
            self.checkpoint_key.encode("utf-8")
        ).hexdigest()[:20]
        return (
            f"record-{digest}-T{self.token_position:06d}-"
            f"L{self.layer:03d}.json"
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "sequence_id": self.sequence_id,
            "token_position": self.token_position,
            "layer": self.layer,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "RecordKey":
        return cls(
            sequence_id=str(raw["sequence_id"]),
            token_position=int(raw["token_position"]),
            layer=int(raw["layer"]),
        )


@dataclass(frozen=True, slots=True)
class _RecordRef:
    key: RecordKey
    shard: int
    row: int


@dataclass(frozen=True, slots=True)
class _BasisSpec:
    path: Path
    sha256: str
    layer: int
    codec: str
    method: str
    rank: int
    width: int


@dataclass(frozen=True, slots=True)
class DownAggregateScreenResult:
    output_directory: Path
    complete: bool
    status: str
    eligible_records: int
    newly_completed_records: int
    skipped_completed_records: int
    completed_records: int
    soundness_failures: int
    scientific_sha256: str | None
    reference_hashes: Mapping[str, str]
    down_aggregate_table: Path
    soundness_table: Path
    resume_command: str | None


def _text(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="strict")
    return str(value)


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(
        np.asarray(values, dtype=np.float64)
    )
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json(path: Path, value: object) -> None:
    _atomic_write(
        path,
        (
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8"),
    )


class _RecordCheckpoint:
    def __init__(self, path: Path, *, fingerprint: str) -> None:
        self.path = path.resolve()
        self.record_directory = (
            self.path.parent / f"{self.path.stem}_records"
        ).resolve()
        self.fingerprint = fingerprint
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("format") != CHECKPOINT_FORMAT:
                raise ValueError("unsupported down aggregate checkpoint")
            if payload.get("fingerprint") != fingerprint:
                raise ValueError(
                    "down aggregate checkpoint fingerprint mismatch"
                )
            if not isinstance(payload.get("completed"), dict):
                raise ValueError("checkpoint completed field is invalid")
            self._payload = payload
        else:
            self._payload = {
                "format": CHECKPOINT_FORMAT,
                "fingerprint": fingerprint,
                "completed": {},
            }
            _atomic_json(self.path, self._payload)

    def is_complete(self, key: RecordKey) -> bool:
        return key.checkpoint_key in self._payload["completed"]

    def completed_count(self) -> int:
        return len(self._payload["completed"])

    def _result_path(self, entry: Mapping[str, object]) -> Path:
        result = (self.path.parent / str(entry["path"])).resolve()
        try:
            result.relative_to(self.record_directory)
        except ValueError as exc:
            raise ValueError(
                "record checkpoint path escapes its directory"
            ) from exc
        return result

    def load(self, key: RecordKey) -> dict[str, Any]:
        try:
            entry = self._payload["completed"][key.checkpoint_key]
        except KeyError as exc:
            raise KeyError(f"record is not checkpointed: {key}") from exc
        path = self._result_path(entry)
        if not path.is_file() or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"record checkpoint checksum failure: {path}")
        result = json.loads(path.read_text(encoding="utf-8"))
        if RecordKey.from_dict(result["record"]) != key:
            raise ValueError("record checkpoint contains the wrong key")
        return result

    def commit(
        self, key: RecordKey, result: Mapping[str, object]
    ) -> dict[str, Any]:
        normalized = json.loads(
            json.dumps(result, allow_nan=False, sort_keys=True)
        )
        normalized["record"] = key.as_dict()
        payload = _canonical_json_bytes(normalized)
        digest = hashlib.sha256(payload).hexdigest()
        if self.is_complete(key):
            current = self.load(key)
            if hashlib.sha256(
                _canonical_json_bytes(current)
            ).hexdigest() != digest:
                raise ValueError(
                    "completed record has different scientific results"
                )
            return current
        path = self.record_directory / key.filename
        _atomic_write(path, payload)
        updated = json.loads(json.dumps(self._payload))
        updated["completed"][key.checkpoint_key] = {
            "record": key.as_dict(),
            "path": str(path.relative_to(self.path.parent)),
            "sha256": digest,
        }
        _atomic_json(self.path, updated)
        self._payload = updated
        return normalized


def _validate_config(
    config: DownAggregateScreenConfig,
) -> tuple[dict[str, int], str]:
    if config.split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}")
    geometry = {
        key: int(value) for key, value in config.expected_geometry.items()
    }
    if set(geometry) != set(QWEN_GEOMETRY):
        raise ValueError("expected_geometry fields are incomplete")
    if int(geometry["experts_per_token"]) != 8:
        raise ValueError(
            "routed down aggregate screen requires eight selected experts"
        )
    if int(geometry["expert_size"]) % 32:
        raise ValueError("down input width must be Q8 block aligned")
    if not config.codecs or len(set(config.codecs)) != len(config.codecs):
        raise ValueError("codecs must be nonempty and unique")
    from .codecs import get_codec

    for codec in config.codecs:
        get_codec(codec)
    if not config.methods or len(set(config.methods)) != len(config.methods):
        raise ValueError("methods must be nonempty and unique")
    if any(not str(method).strip() for method in config.methods):
        raise ValueError("basis method names must be nonempty")
    if (
        not config.ranks
        or tuple(sorted(set(config.ranks))) != tuple(config.ranks)
        or config.ranks[0] < 0
        or config.ranks[-1] > geometry["expert_size"]
    ):
        raise ValueError("rank grid is invalid")
    if (
        not config.coefficient_precisions
        or len(set(config.coefficient_precisions))
        != len(config.coefficient_precisions)
        or any(
            precision not in (4, 8, 16, 32, 64)
            for precision in config.coefficient_precisions
        )
    ):
        raise ValueError("coefficient precision grid is invalid")
    target_dtype(config.target_dtype)
    digest = config.expected_model_sha256.lower()
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError("expected model SHA-256 is malformed")
    if config.synthetic_fixture:
        if digest == AUTHORITATIVE_MODEL_SHA256:
            raise ValueError(
                "synthetic fixture may not use authoritative model hash"
            )
    elif digest != AUTHORITATIVE_MODEL_SHA256:
        raise ValueError(
            "genuine screen must use the authoritative model SHA-256"
        )
    if config.residual_row_alignment <= 0:
        raise ValueError("residual row alignment must be positive")
    missing_splits = sorted(
        sequence
        for sequence, split in config.sequence_splits.items()
        if split not in VALID_SPLITS
    )
    if missing_splits:
        raise ValueError(
            f"sequence split map has invalid assignments: {missing_splits}"
        )
    evidence = (
        SYNTHETIC_EVIDENCE_GRADE
        if config.synthetic_fixture
        else config.evidence_grade
    )
    return geometry, evidence


def _manifest_preflight(
    config: DownAggregateScreenConfig,
    geometry: Mapping[str, int],
) -> tuple[TraceDataset, str]:
    model_path = Path(config.model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    observed_model_hash = sha256_file(model_path)
    if observed_model_hash != config.expected_model_sha256.lower():
        raise ValueError("model SHA-256 does not match aggregate screen")
    dataset = TraceDataset.open(
        config.compact_manifest,
        expected_model_sha256=observed_model_hash,
        expected_geometry=geometry,
        allow_legacy_v1=False,
    )
    if dataset.manifest.capture_mode != "compact":
        raise ValueError("down aggregate screen requires compact trace v2")
    dataset.validate(
        require_complete_layers=True,
        require_callback_equivalence=True,
    )
    if os.path.normcase(str(Path(dataset.manifest.model_path).resolve())) != (
        os.path.normcase(str(model_path))
    ):
        raise ValueError("trace manifest records a different model path")
    return dataset, sha256_file(Path(config.compact_manifest).resolve())


def _collect_record_refs(
    dataset: TraceDataset,
    *,
    sequence_splits: Mapping[str, str],
    split: str,
) -> tuple[_RecordRef, ...]:
    references: list[_RecordRef] = []
    seen: set[RecordKey] = set()
    for shard, arrays in enumerate(dataset.iter_shards()):
        for row in range(len(arrays["layer"])):
            sequence = _text(arrays["sequence_id"][row])
            if sequence not in sequence_splits:
                raise ValueError(
                    f"trace sequence {sequence!r} lacks a split assignment"
                )
            if sequence_splits[sequence] != split:
                continue
            key = RecordKey(
                sequence,
                int(arrays["token_position"][row]),
                int(arrays["layer"][row]),
            )
            if key in seen:
                raise ValueError(f"duplicate aggregate record {key}")
            seen.add(key)
            references.append(_RecordRef(key, shard, row))
    if not references:
        raise ValueError(f"trace contains no records for split {split}")
    return tuple(references)


def _basis_spec(
    config: DownAggregateScreenConfig,
    *,
    codec: str,
    layer: int,
    method: str,
    width: int,
) -> _BasisSpec:
    rank = max(config.ranks)
    stem = f"layer-{layer:02d}_down_{method}_r{rank:04d}"
    root = Path(config.basis_root).resolve() / codec
    path = root / f"{stem}.npy"
    metadata_path = root / f"{stem}.json"
    if not path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"saved down basis checkpoint is incomplete: {stem}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "schema": "rankbounds-basis-checkpoint-v1",
        "method": method,
        "layer": layer,
        "projection": "down",
        "rank": rank,
        "width": width,
    }
    mismatches = {
        key: (value, metadata.get(key))
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f"down basis checkpoint mismatch for {stem}: {mismatches}"
        )
    digest = sha256_file(path)
    if digest != metadata.get("basis_sha256"):
        raise ValueError(f"down basis checksum mismatch: {path}")
    with path.open("rb") as stream:
        values = np.load(stream, allow_pickle=False)
    if values.dtype != np.float64 or values.shape != (width, rank):
        raise ValueError(
            f"down basis has dtype/shape {values.dtype}/{values.shape}"
        )
    return _BasisSpec(
        path=path,
        sha256=digest,
        layer=layer,
        codec=codec,
        method=method,
        rank=rank,
        width=width,
    )


def _basis_catalog(
    config: DownAggregateScreenConfig,
    geometry: Mapping[str, int],
) -> Mapping[tuple[str, int, str], _BasisSpec]:
    result: dict[tuple[str, int, str], _BasisSpec] = {}
    for codec in config.codecs:
        for layer in range(int(geometry["layers"])):
            for method in config.methods:
                result[(codec, layer, method)] = _basis_spec(
                    config,
                    codec=codec,
                    layer=layer,
                    method=method,
                    width=int(geometry["expert_size"]),
                )
    return MappingProxyType(result)


def _load_bases(
    catalog: Mapping[tuple[str, int, str], _BasisSpec],
    *,
    codec: str,
    layer: int,
    methods: Sequence[str],
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for method in methods:
        spec = catalog[(codec, layer, method)]
        with spec.path.open("rb") as stream:
            values = np.load(stream, allow_pickle=False)
        values.flags.writeable = False
        result[method] = values
    return result


def _ordered_weighted_sum(
    outputs: Sequence[np.ndarray],
    weights: np.ndarray,
) -> np.ndarray:
    if len(outputs) != len(weights):
        raise ValueError("ordered aggregate output/weight counts differ")
    if not outputs:
        raise ValueError("ordered aggregate requires expert outputs")
    total = np.zeros_like(
        np.asarray(outputs[0], dtype=np.float64)
    )
    for slot in range(len(outputs)):
        weighted = np.asarray(
            float(weights[slot])
            * np.asarray(outputs[slot], dtype=np.float64),
            dtype=np.float64,
        )
        total = np.asarray(total + weighted, dtype=np.float64)
    return total


def _fallback_accounting(
    input_width: int,
    unresolved: np.ndarray,
    *,
    experts: int,
    alignment: int,
) -> dict[str, object]:
    rows = tuple(map(int, np.flatnonzero(unresolved)))
    per_expert = account_exact_residual_rows(
        input_width,
        rows,
        scales_resident=True,
        alignment=alignment,
    )
    multiplied_fields = (
        "logical_symbol_bits",
        "logical_packed_bytes",
        "actual_packed_payload_bytes",
        "scale_dependency_bytes",
        "incremental_scale_bytes",
        "record_payload_bytes",
        "alignment_padding_bytes",
        "requested_aligned_bytes",
        "contiguous_span_bytes",
        "page_rounded_bytes",
    )
    totals = {
        field: int(getattr(per_expert, field)) * experts
        for field in multiplied_fields
    }
    return {
        "selected_experts": experts,
        "aggregate_unresolved_coordinates": len(rows),
        "exact_residual_rows": experts * len(rows),
        "per_expert": per_expert.as_dict(),
        "totals": totals,
    }


def _common_configuration(
    *,
    config: DownAggregateScreenConfig,
    evidence_grade: str,
    trace_hash: str,
    codec: str,
    point: GridPoint,
) -> dict[str, object]:
    return {
        "run_id": config.run_id,
        "model_sha256": config.expected_model_sha256.lower(),
        "trace_manifest_sha256": trace_hash,
        "split": config.split,
        "evidence_grade": evidence_grade,
        "codec": codec,
        "basis_method": point.method,
        "rank": point.rank,
        "coefficient_precision": point.coefficient_precision,
        "target_dtype": np.dtype(config.target_dtype).name,
    }


def _record_result(
    *,
    config: DownAggregateScreenConfig,
    evidence_grade: str,
    trace_hash: str,
    arrays: Mapping[str, np.ndarray],
    row: int,
    loaders: Mapping[str, GroupLoader],
    catalog: Mapping[tuple[str, int, str], _BasisSpec],
) -> dict[str, object]:
    sequence_id = _text(arrays["sequence_id"][row])
    layer = int(arrays["layer"][row])
    selected_experts = np.asarray(
        arrays["selected_experts"][row], dtype=np.int64
    )
    routing_weights = np.asarray(
        arrays["routing_weights"][row], dtype=np.float64
    )
    x_down = np.asarray(arrays["x_down"][row])
    if selected_experts.shape != (8,) or routing_weights.shape != (8,):
        raise ValueError("aggregate record must contain eight routed experts")
    if x_down.shape[0] != 8:
        raise ValueError("aggregate x_down selected-expert axis is not eight")

    record_configurations: list[dict[str, object]] = []
    authoritative_hash: str | None = None
    for codec in config.codecs:
        bases = _load_bases(
            catalog,
            codec=codec,
            layer=layer,
            methods=config.methods,
        )
        states: dict[
            GridPoint, dict[str, list[np.ndarray]]
        ] = {
            GridPoint(method, rank, precision): {
                "centres": [],
                "radii": [],
                "unresolved": [],
            }
            for method in config.methods
            for precision in config.coefficient_precisions
            for rank in config.ranks
        }
        exact_outputs: list[np.ndarray] = []
        expert_interval_failures = {
            point: 0 for point in states
        }
        expert_sealed_failures = {
            point: 0 for point in states
        }
        output_size: int | None = None
        input_size: int | None = None

        for slot in range(8):
            expert = int(selected_experts[slot])
            key = GroupKey(layer, "down", expert)
            with loaders[codec](key) as group:
                if getattr(group, "key", key) != key:
                    raise ValueError("down group loader returned wrong key")
                if str(getattr(group, "codec", codec)) != codec:
                    raise ValueError("down group loader returned wrong codec")
                if input_size is None:
                    input_size = int(group.input_size)
                    output_size = int(group.output_size)
                elif (
                    input_size != int(group.input_size)
                    or output_size != int(group.output_size)
                ):
                    raise ValueError(
                        "selected down projections have inconsistent shapes"
                    )
                activation = np.asarray(
                    x_down[slot], dtype=np.float64
                )
                prepared = prepare_projection_grid(
                    group.base,
                    group.residual,
                    bases,
                    ranks=config.ranks,
                    coefficient_precisions=(
                        config.coefficient_precisions
                    ),
                )
                occurrence = prepared.prepare_activation(
                    activation, target=config.target_dtype
                )
                exact = np.asarray(
                    group.authoritative @ activation,
                    dtype=np.float64,
                )
                if not np.all(np.isfinite(exact)):
                    raise ValueError(
                        "nonfinite authoritative down output"
                    )
                exact_outputs.append(exact)
                rounded_exact = np.asarray(
                    exact, dtype=target_dtype(config.target_dtype)
                )
                for point, destination in states.items():
                    result = occurrence.evaluate(
                        point.method,
                        point.rank,
                        point.coefficient_precision,
                    )
                    interval_bad = (
                        (exact < result.seal.lower)
                        | (exact > result.seal.upper)
                    )
                    sealed = result.seal.sealed
                    sealed_bad = np.zeros(sealed.shape, dtype=bool)
                    if np.any(sealed):
                        sealed_bad[sealed] = ~same_target_bits(
                            result.seal.rounded[sealed],
                            rounded_exact[sealed],
                            config.target_dtype,
                        )
                    expert_interval_failures[point] += int(
                        np.count_nonzero(interval_bad)
                    )
                    expert_sealed_failures[point] += int(
                        np.count_nonzero(sealed_bad)
                    )
                    destination["centres"].append(
                        np.array(result.centre, copy=True)
                    )
                    destination["radii"].append(
                        np.array(result.radius, copy=True)
                    )
                    destination["unresolved"].append(
                        np.array(result.unresolved, copy=True)
                    )
                del occurrence, prepared

        assert input_size is not None and output_size is not None
        ordered_reference = _ordered_weighted_sum(
            exact_outputs, routing_weights
        )
        codec_reference_hash = _array_sha256(ordered_reference)
        if authoritative_hash is None:
            authoritative_hash = codec_reference_hash
        elif authoritative_hash != codec_reference_hash:
            raise ValueError(
                "authoritative aggregate changed between codecs"
            )
        rounded_reference = np.asarray(
            ordered_reference, dtype=target_dtype(config.target_dtype)
        )

        prior_aggregate_deficits: dict[
            tuple[str, int], tuple[int, np.ndarray]
        ] = {}
        for point, source in states.items():
            centres = np.stack(source["centres"], axis=0)
            radii = np.stack(source["radii"], axis=0)
            expert_unresolved = np.stack(
                source["unresolved"], axis=0
            )
            aggregate = routed_aggregate_bound(
                centres,
                radii,
                routing_weights,
                target=config.target_dtype,
            )
            interval_bad = (
                (ordered_reference < aggregate.seal.lower)
                | (ordered_reference > aggregate.seal.upper)
            )
            aggregate_sealed = aggregate.seal.sealed
            sealed_bad = np.zeros(aggregate_sealed.shape, dtype=bool)
            if np.any(aggregate_sealed):
                sealed_bad[aggregate_sealed] = ~same_target_bits(
                    aggregate.seal.rounded[aggregate_sealed],
                    rounded_reference[aggregate_sealed],
                    config.target_dtype,
                )
            unresolved = ~aggregate_sealed
            mixed = np.asarray(
                aggregate.seal.rounded,
                dtype=target_dtype(config.target_dtype),
            ).copy()
            mixed[unresolved] = rounded_reference[unresolved]
            fallback_bad = ~same_target_bits(
                mixed, rounded_reference, config.target_dtype
            )
            any_expert_unresolved = np.any(
                expert_unresolved, axis=0
            )
            all_experts_sealed = ~any_expert_unresolved
            aggregate_easier = aggregate_sealed & any_expert_unresolved
            misleading = aggregate_sealed != all_experts_sealed
            absolute_weights = np.abs(routing_weights)[:, np.newaxis]
            expanded_weights = np.broadcast_to(
                absolute_weights, expert_unresolved.shape
            )
            unresolved_weight_values = expanded_weights[
                expert_unresolved
            ]
            resolved_weight_values = expanded_weights[
                ~expert_unresolved
            ]
            fallback = _fallback_accounting(
                input_size,
                unresolved,
                experts=8,
                alignment=config.residual_row_alignment,
            )
            prior = prior_aggregate_deficits.get(
                (point.method, point.coefficient_precision)
            )
            unresolved_row_geometry, current_deficit_ulps = (
                _unresolved_row_geometry(
                    centre=aggregate.centre,
                    radius=aggregate.radius,
                    seal=aggregate.seal,
                    reference_rounded=rounded_reference,
                    target=config.target_dtype,
                    previous_deficit_ulps=(
                        None if prior is None else prior[1]
                    ),
                    previous_rank=(
                        None if prior is None else prior[0]
                    ),
                )
            )
            prior_aggregate_deficits[
                (point.method, point.coefficient_precision)
            ] = (point.rank, current_deficit_ulps)
            failures = {
                "expert_interval_containment": (
                    expert_interval_failures[point]
                ),
                "expert_sealed_bits": expert_sealed_failures[point],
                "aggregate_interval_containment": int(
                    np.count_nonzero(interval_bad)
                ),
                "aggregate_sealed_bits": int(
                    np.count_nonzero(sealed_bad)
                ),
                "aggregate_exact_fallback_bits": int(
                    np.count_nonzero(fallback_bad)
                ),
            }
            common = _common_configuration(
                config=config,
                evidence_grade=evidence_grade,
                trace_hash=trace_hash,
                codec=codec,
                point=point,
            )
            record_configurations.append(
                {
                    **common,
                    "rows": output_size,
                    "aggregate_unresolved_rows": int(
                        np.count_nonzero(unresolved)
                    ),
                    "aggregate_complete": bool(
                        not np.any(unresolved)
                    ),
                    "aggregate_seals_with_expert_unresolved": int(
                        np.count_nonzero(aggregate_easier)
                    ),
                    "expert_sealing_misleading_cases": int(
                        np.count_nonzero(misleading)
                    ),
                    "expert_unresolved_rows": int(
                        np.count_nonzero(expert_unresolved)
                    ),
                    "routing_weight_unresolved_sum": float(
                        np.sum(
                            unresolved_weight_values,
                            dtype=np.float64,
                        )
                    ),
                    "routing_weight_unresolved_count": int(
                        unresolved_weight_values.size
                    ),
                    "routing_weight_resolved_sum": float(
                        np.sum(
                            resolved_weight_values,
                            dtype=np.float64,
                        )
                    ),
                    "routing_weight_resolved_count": int(
                        resolved_weight_values.size
                    ),
                    "fallback": fallback,
                    "unresolved_row_geometry": (
                        unresolved_row_geometry
                    ),
                    "failures": failures,
                    "soundness_failures": sum(failures.values()),
                }
            )

    assert authoritative_hash is not None
    return {
        "record": RecordKey(
            sequence_id,
            int(arrays["token_position"][row]),
            layer,
        ).as_dict(),
        "sample_id": _text(arrays["sample_id"][row]),
        "prompt_domain": _text(arrays["prompt_domain"][row]),
        "context_length": int(arrays["context_length"][row]),
        "selected_experts": selected_experts.tolist(),
        "routing_weights": routing_weights.tolist(),
        "routing_order_semantics": (
            "selected_experts/routing_weights/x_down consumed by slot "
            "0 through 7 without sorting"
        ),
        "authoritative_ordered_sum_sha256": authoritative_hash,
        "configurations": record_configurations,
    }


def _table_rows(
    results: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    aggregates: dict[
        tuple[object, ...], dict[str, Any]
    ] = {}
    audits: list[dict[str, object]] = []
    for result in results:
        record = result["record"]
        for item in result["configurations"]:
            key = (
                item["run_id"],
                item["model_sha256"],
                item["trace_manifest_sha256"],
                item["split"],
                item["evidence_grade"],
                item["codec"],
                item["basis_method"],
                item["rank"],
                item["coefficient_precision"],
                item["target_dtype"],
                result["prompt_domain"],
                record["layer"],
            )
            aggregate = aggregates.setdefault(
                key,
                {
                    "occurrences": 0,
                    "unresolved": 0,
                    "complete": 0,
                    "easier": 0,
                    "misleading": 0,
                    "unresolved_weight_sum": 0.0,
                    "unresolved_weight_count": 0,
                    "resolved_weight_sum": 0.0,
                    "resolved_weight_count": 0,
                },
            )
            aggregate["occurrences"] += 1
            aggregate["unresolved"] += int(
                item["aggregate_unresolved_rows"]
            )
            aggregate["complete"] += int(item["aggregate_complete"])
            aggregate["easier"] += int(
                item["aggregate_seals_with_expert_unresolved"]
            )
            aggregate["misleading"] += int(
                item["expert_sealing_misleading_cases"]
            )
            aggregate["unresolved_weight_sum"] += float(
                item["routing_weight_unresolved_sum"]
            )
            aggregate["unresolved_weight_count"] += int(
                item["routing_weight_unresolved_count"]
            )
            aggregate["resolved_weight_sum"] += float(
                item["routing_weight_resolved_sum"]
            )
            aggregate["resolved_weight_count"] += int(
                item["routing_weight_resolved_count"]
            )
            check_sizes = {
                "expert_interval_containment": 8 * int(item["rows"]),
                "expert_sealed_bits": 8 * int(item["rows"]),
                "aggregate_interval_containment": int(item["rows"]),
                "aggregate_sealed_bits": int(item["rows"]),
                "aggregate_exact_fallback_bits": int(item["rows"]),
            }
            for check_name, failures in item["failures"].items():
                audits.append(
                    {
                        **{
                            name: item[name]
                            for name in (
                                "run_id",
                                "model_sha256",
                                "trace_manifest_sha256",
                                "split",
                                "evidence_grade",
                                "codec",
                                "basis_method",
                                "rank",
                                "coefficient_precision",
                                "target_dtype",
                            )
                        },
                        "sequence_id": record["sequence_id"],
                        "token_position": record["token_position"],
                        "context_length": result["context_length"],
                        "layer": record["layer"],
                        "expert": -1,
                        "projection": "down_routed_aggregate",
                        "check_name": check_name,
                        "checks": check_sizes[check_name],
                        "failures": failures,
                        "status": "pass" if int(failures) == 0 else "fail",
                    }
                )

    aggregate_rows: list[dict[str, object]] = []
    for key, values in sorted(aggregates.items()):
        (
            run_id,
            model_sha,
            trace_sha,
            split,
            evidence,
            codec,
            method,
            rank,
            precision,
            target,
            domain,
            layer,
        ) = key
        unresolved_mean = (
            values["unresolved_weight_sum"]
            / values["unresolved_weight_count"]
            if values["unresolved_weight_count"]
            else None
        )
        resolved_mean = (
            values["resolved_weight_sum"]
            / values["resolved_weight_count"]
            if values["resolved_weight_count"]
            else None
        )
        routing_effect = json.dumps(
            {
                "mean_abs_weight_expert_unresolved": unresolved_mean,
                "mean_abs_weight_expert_resolved": resolved_mean,
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        aggregate_rows.append(
            {
                "run_id": run_id,
                "model_sha256": model_sha,
                "trace_manifest_sha256": trace_sha,
                "split": split,
                "evidence_grade": evidence,
                "codec": codec,
                "basis_method": method,
                "rank": rank,
                "coefficient_precision": precision,
                "target_dtype": target,
                "prompt_domain": domain,
                "layer": layer,
                "occurrences": values["occurrences"],
                "aggregate_unresolved_rows": values["unresolved"],
                "aggregate_complete_fraction": (
                    values["complete"] / values["occurrences"]
                ),
                "aggregate_seals_with_expert_unresolved": values[
                    "easier"
                ],
                "expert_sealing_misleading_cases": values["misleading"],
                "routing_weight_effect": routing_effect,
            }
        )
    return aggregate_rows, audits


def run_down_aggregate_screen(
    config: DownAggregateScreenConfig,
    *,
    group_loader_factory: GroupLoaderFactory | None = None,
    max_new_records: int | None = None,
    resume_command: str | None = None,
) -> DownAggregateScreenResult:
    """Run or resume the whole-record routed-down aggregate screen."""

    geometry, evidence_grade = _validate_config(config)
    if max_new_records is not None and max_new_records < 0:
        raise ValueError("max_new_records must be nonnegative")
    if not config.synthetic_fixture and group_loader_factory is not None:
        raise ValueError(
            "genuine aggregate screen must use read-only Q8Store"
        )
    if config.synthetic_fixture and group_loader_factory is None:
        raise ValueError(
            "synthetic aggregate screen requires an explicit loader"
        )
    dataset, trace_hash = _manifest_preflight(config, geometry)
    references = _collect_record_refs(
        dataset,
        sequence_splits=config.sequence_splits,
        split=config.split,
    )
    catalog = _basis_catalog(config, geometry)
    basis_hashes = sorted(spec.sha256 for spec in catalog.values())
    fingerprint = _sha256_json(
        {
            "model_sha256": config.expected_model_sha256.lower(),
            "trace_manifest_sha256": trace_hash,
            "split": config.split,
            "sequence_splits": dict(sorted(config.sequence_splits.items())),
            "codecs": list(config.codecs),
            "methods": list(config.methods),
            "ranks": list(config.ranks),
            "coefficient_precisions": list(
                config.coefficient_precisions
            ),
            "target_dtype": np.dtype(config.target_dtype).name,
            "basis_hashes": basis_hashes,
            "residual_row_alignment": config.residual_row_alignment,
            "bound_evaluator": BOUND_EVALUATOR_ID,
            "seal_deficit_diagnostic": SEAL_DEFICIT_DIAGNOSTIC_ID,
        }
    )
    output = Path(config.output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = _RecordCheckpoint(
        output / "checkpoint.json", fingerprint=fingerprint
    )

    store: Q8Store | None = None
    if config.synthetic_fixture:
        assert group_loader_factory is not None
        loaders = {
            codec: group_loader_factory(codec)
            for codec in config.codecs
        }
    else:
        store = Q8Store(config.model_path)
        loaders = {
            codec: (
                lambda key, selected_codec=codec: open_q8_projection_group(
                    store, key, codec=selected_codec
                )
            )
            for codec in config.codecs
        }

    refs_by_shard: dict[int, list[_RecordRef]] = {}
    for reference in references:
        refs_by_shard.setdefault(reference.shard, []).append(reference)
    newly_completed = 0
    skipped = 0
    stopped = False
    for shard in sorted(refs_by_shard):
        pending = refs_by_shard[shard]
        if all(checkpoint.is_complete(item.key) for item in pending):
            skipped += len(pending)
            continue
        arrays = dataset.read_shard(shard)
        for reference in pending:
            if checkpoint.is_complete(reference.key):
                skipped += 1
                continue
            if (
                max_new_records is not None
                and newly_completed >= max_new_records
            ):
                stopped = True
                break
            result = _record_result(
                config=config,
                evidence_grade=evidence_grade,
                trace_hash=trace_hash,
                arrays=arrays,
                row=reference.row,
                loaders=loaders,
                catalog=catalog,
            )
            checkpoint.commit(reference.key, result)
            newly_completed += 1
        if stopped:
            break

    completed_results = [
        checkpoint.load(reference.key)
        for reference in references
        if checkpoint.is_complete(reference.key)
    ]
    complete = all(
        checkpoint.is_complete(reference.key)
        for reference in references
    )
    aggregate_rows, audit_rows = _table_rows(completed_results)
    aggregate_table = output / "down_aggregate_sealing.csv"
    soundness_table = output / "soundness_audit.csv"
    write_study_rows(aggregate_table, aggregate_rows)
    write_study_rows(soundness_table, audit_rows)

    failures = sum(
        int(item["soundness_failures"])
        for result in completed_results
        for item in result["configurations"]
    )
    scientific_map = {
        RecordKey.from_dict(result["record"]).checkpoint_key: result
        for result in completed_results
    }
    scientific_sha = (
        _sha256_json(scientific_map) if complete else None
    )
    reference_hashes = {
        RecordKey.from_dict(result["record"]).checkpoint_key: str(
            result["authoritative_ordered_sum_sha256"]
        )
        for result in completed_results
    }
    status = (
        "scientifically_blocked"
        if failures
        else ("complete" if complete else "awaiting_resume")
    )
    effective_resume = (
        None
        if complete or failures
        else (
            resume_command
            or "rerun run_down_aggregate_screen with identical config"
        )
    )
    summary = {
        "format": SUMMARY_FORMAT,
        "status": status,
        "complete": complete,
        "run_id": config.run_id,
        "split": config.split,
        "evidence_grade": evidence_grade,
        "synthetic_fixture": config.synthetic_fixture,
        "model_sha256": config.expected_model_sha256.lower(),
        "trace_manifest_sha256": trace_hash,
        "eligible_records": len(references),
        "completed_records": len(completed_results),
        "newly_completed_records": newly_completed,
        "skipped_completed_records": skipped,
        "soundness_failures": failures,
        "scientific_sha256": scientific_sha,
        "reference_hashes": reference_hashes,
        "resume_command": effective_resume,
        "bounded_memory_order": (
            "record -> codec -> selected slot; one Q8 projection prepared "
            "at a time"
        ),
        "bound_evaluator": BOUND_EVALUATOR_ID,
        "seal_deficit_diagnostic": SEAL_DEFICIT_DIAGNOSTIC_ID,
    }
    _atomic_json(output / "summary.json", summary)
    return DownAggregateScreenResult(
        output_directory=output,
        complete=complete,
        status=status,
        eligible_records=len(references),
        newly_completed_records=newly_completed,
        skipped_completed_records=skipped,
        completed_records=len(completed_results),
        soundness_failures=failures,
        scientific_sha256=scientific_sha,
        reference_hashes=MappingProxyType(reference_hashes),
        down_aggregate_table=aggregate_table,
        soundness_table=soundness_table,
        resume_command=effective_resume,
    )


def _comma_values(value: str, *, integer: bool) -> tuple[Any, ...]:
    parts = tuple(item.strip() for item in value.split(",") if item.strip())
    if not parts:
        raise argparse.ArgumentTypeError("comma-separated value is empty")
    try:
        return tuple(int(item) for item in parts) if integer else parts
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected comma-separated integers"
        ) from exc


def _sequence_split_map(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result: dict[str, str] = {}
    for split in VALID_SPLITS:
        values = payload.get(split)
        if not isinstance(values, list):
            raise ValueError(f"split config is missing list {split!r}")
        for sequence in values:
            name = str(sequence)
            if name in result:
                raise ValueError(f"sequence appears in two splits: {name}")
            result[name] = split
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI for a resumable genuine routed-down aggregate screen."""

    parser = argparse.ArgumentParser(
        description="Run the bounded routed-down aggregate sealing screen"
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--basis-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--split", choices=VALID_SPLITS, default="test")
    parser.add_argument("--codecs", default="high2_centered")
    parser.add_argument(
        "--methods",
        default=(
            "activation_pca,residual_svd,joint_greedy,random_control"
        ),
    )
    parser.add_argument("--ranks", default="0,8,16,32,64")
    parser.add_argument("--coefficient-precisions", default="64")
    parser.add_argument(
        "--target-dtype", choices=("float16", "float32"), default="float32"
    )
    parser.add_argument("--run-id", default="down-aggregate-screen")
    parser.add_argument("--max-new-records", type=int)
    args = parser.parse_args(argv)
    config = DownAggregateScreenConfig(
        model_path=args.model,
        compact_manifest=args.manifest,
        basis_root=args.basis_root,
        output_directory=args.output,
        sequence_splits=_sequence_split_map(args.splits),
        split=args.split,
        codecs=_comma_values(args.codecs, integer=False),
        methods=_comma_values(args.methods, integer=False),
        ranks=_comma_values(args.ranks, integer=True),
        coefficient_precisions=_comma_values(
            args.coefficient_precisions, integer=True
        ),
        target_dtype=args.target_dtype,
        run_id=args.run_id,
    )
    result = run_down_aggregate_screen(
        config,
        max_new_records=args.max_new_records,
    )
    print(
        json.dumps(
            {
                "status": result.status,
                "complete": result.complete,
                "completed_records": result.completed_records,
                "eligible_records": result.eligible_records,
                "soundness_failures": result.soundness_failures,
                "output": str(result.output_directory),
            },
            allow_nan=False,
            sort_keys=True,
        )
    )
    return 0 if result.soundness_failures == 0 else 2


__all__ = [
    "BOUND_EVALUATOR_ID",
    "DownAggregateScreenConfig",
    "DownAggregateScreenResult",
    "RecordKey",
    "main",
    "run_down_aggregate_screen",
]


if __name__ == "__main__":  # pragma: no cover - CLI wrapper.
    raise SystemExit(main())

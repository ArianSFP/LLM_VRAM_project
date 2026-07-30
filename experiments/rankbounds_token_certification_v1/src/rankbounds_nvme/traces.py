"""Versioned genuine-Qwen activation trace adapter and validator."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np


TRACE_FORMAT = "rankbounds-qwen-trace-v1"
QWEN36_35B_A3B_GEOMETRY = {
    "layers": 40,
    "experts": 256,
    "experts_per_token": 8,
    "hidden_size": 2048,
    "expert_size": 512,
}
MANDATORY_ARRAYS = (
    "sample_id",
    "sequence_id",
    "token_position",
    "prompt_domain",
    "context_length",
    "layer",
    "x_gu",
    "selected_experts",
    "routing_weights",
    "gate_reference",
    "up_reference",
    "swiglu_reference",
    "down_reference",
    "aggregate_reference",
)
FLOAT_ARRAYS = (
    "x_gu",
    "routing_weights",
    "gate_reference",
    "up_reference",
    "swiglu_reference",
    "down_reference",
    "aggregate_reference",
)
SEMANTIC_ARRAYS = (
    "x_gu",
    "selected_experts",
    "routing_weights",
    "gate_reference",
    "up_reference",
    "swiglu_reference",
    "down_reference",
    "aggregate_reference",
)
REQUIRED_BACKEND_FIELDS = (
    "name",
    "commit",
    "build_flags",
    "kernel_identifiers",
    "arithmetic_contract",
    "used_for_timing",
    "instrumented_output_match",
)
REQUIRED_SEMANTICS_FIELDS = (
    "target_dtype",
    "array_dtypes",
    "tensor_semantics",
    "routing_weight_stage",
    "gate_up_materialization",
    "swiglu_materialization",
)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TraceShard:
    path: Path
    sha256: str
    records: int


@dataclass(frozen=True)
class TraceManifest:
    path: Path
    model_sha256: str
    backend: dict[str, object]
    geometry: dict[str, int]
    shards: tuple[TraceShard, ...]
    semantics: dict[str, object]

    @classmethod
    def load(cls, path: str | Path) -> "TraceManifest":
        manifest_path = Path(path).resolve()
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if raw.get("format") != TRACE_FORMAT:
            raise ValueError(
                f"trace format must be {TRACE_FORMAT!r}, got {raw.get('format')!r}"
            )
        shards = tuple(
            TraceShard(
                path=(manifest_path.parent / entry["path"]).resolve(),
                sha256=str(entry["sha256"]).lower(),
                records=int(entry["records"]),
            )
            for entry in raw.get("shards", [])
        )
        return cls(
            path=manifest_path,
            model_sha256=str(raw["model_sha256"]).lower(),
            backend=dict(raw.get("backend", {})),
            geometry={key: int(value) for key, value in raw["geometry"].items()},
            shards=shards,
            semantics=dict(raw.get("semantics", {})),
        )


@dataclass(frozen=True)
class TraceValidation:
    shards: int
    records: int
    sequences: int
    layers: tuple[int, ...]
    finite_fraction: float


class TraceDataset:
    def __init__(
        self,
        manifest: TraceManifest,
        *,
        expected_geometry: dict[str, int] | None = None,
    ):
        self.manifest = manifest
        self.expected_geometry = (
            None
            if expected_geometry is None
            else {key: int(value) for key, value in expected_geometry.items()}
        )

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        expected_model_sha256: str | None = None,
        expected_geometry: dict[str, int] | None = None,
    ) -> "TraceDataset":
        manifest = TraceManifest.load(path)
        if (
            expected_model_sha256 is not None
            and manifest.model_sha256 != expected_model_sha256.lower()
        ):
            raise ValueError(
                "trace model SHA-256 does not match the authoritative GGUF"
            )
        return cls(manifest, expected_geometry=expected_geometry)

    def iter_shards(self) -> Iterator[dict[str, np.ndarray]]:
        for shard in self.manifest.shards:
            if not shard.path.is_file():
                raise FileNotFoundError(shard.path)
            actual_hash = sha256_file(shard.path)
            if actual_hash.lower() != shard.sha256:
                raise ValueError(f"trace shard checksum mismatch: {shard.path}")
            with np.load(shard.path, allow_pickle=False) as archive:
                missing = [name for name in MANDATORY_ARRAYS if name not in archive]
                if missing:
                    raise ValueError(
                        f"trace shard {shard.path} misses arrays: {', '.join(missing)}"
                    )
                yield {name: np.asarray(archive[name]) for name in archive.files}

    def validate(self) -> TraceValidation:
        self._validate_contract()
        geometry = self.manifest.geometry
        required_geometry = {
            "layers",
            "experts",
            "experts_per_token",
            "hidden_size",
            "expert_size",
        }
        missing_geometry = required_geometry - geometry.keys()
        if missing_geometry:
            raise ValueError(
                f"trace geometry misses: {', '.join(sorted(missing_geometry))}"
            )
        if not self.manifest.shards:
            raise ValueError("trace manifest has no shards")
        if self.expected_geometry is not None:
            mismatches = {
                key: (self.expected_geometry[key], geometry.get(key))
                for key in self.expected_geometry
                if geometry.get(key) != self.expected_geometry[key]
            }
            if mismatches:
                raise ValueError(
                    f"trace geometry does not match authoritative model: {mismatches}"
                )
        if any(geometry[key] <= 0 for key in required_geometry):
            raise ValueError("trace geometry values must be positive")

        record_total = 0
        sequence_ids: set[str] = set()
        seen_keys: set[tuple[str, int, int]] = set()
        layers_seen: set[int] = set()
        finite_values = 0
        numeric_values = 0

        for shard_spec, arrays in zip(
            self.manifest.shards, self.iter_shards(), strict=True
        ):
            counts = {name: int(arrays[name].shape[0]) for name in MANDATORY_ARRAYS}
            if len(set(counts.values())) != 1:
                raise ValueError(f"inconsistent leading dimensions in {shard_spec.path}")
            records = next(iter(counts.values()))
            if records <= 0:
                raise ValueError(f"trace shard has no records: {shard_spec.path}")
            if records != shard_spec.records:
                raise ValueError(
                    f"manifest says {shard_spec.records} records but "
                    f"{shard_spec.path} contains {records}"
                )
            self._validate_shapes(arrays, records)
            self._validate_declared_dtypes(arrays, shard_spec.path)

            expert_ids = np.asarray(arrays["selected_experts"])
            if expert_ids.dtype.kind not in "iu":
                raise ValueError(
                    f"selected_experts must be integer in {shard_spec.path}"
                )
            if np.any(expert_ids < 0) or np.any(expert_ids >= geometry["experts"]):
                raise ValueError(f"expert ID out of range in {shard_spec.path}")
            if np.any(
                np.apply_along_axis(
                    lambda row: len(np.unique(row)) != row.size,
                    1,
                    expert_ids,
                )
            ):
                raise ValueError(
                    f"selected experts must be unique per record in {shard_spec.path}"
                )
            layer_raw = np.asarray(arrays["layer"])
            if layer_raw.dtype.kind not in "iu":
                raise ValueError(f"layer must be integer in {shard_spec.path}")
            layer_values = layer_raw.astype(np.int64, copy=False)
            if np.any(layer_values < 0) or np.any(layer_values >= geometry["layers"]):
                raise ValueError(f"layer out of range in {shard_spec.path}")
            for name in ("token_position", "context_length"):
                index_values = np.asarray(arrays[name])
                if index_values.dtype.kind not in "iu":
                    raise ValueError(
                        f"{name} must be integer in {shard_spec.path}"
                    )
                if np.any(index_values < 0):
                    raise ValueError(
                        f"{name} must be nonnegative in {shard_spec.path}"
                    )
            routing = np.asarray(arrays["routing_weights"])
            if np.any(routing < 0):
                raise ValueError(
                    f"routing weights must be nonnegative in {shard_spec.path}"
                )

            for index in range(records):
                sequence = str(arrays["sequence_id"][index])
                key = (
                    sequence,
                    int(arrays["token_position"][index]),
                    int(layer_values[index]),
                )
                if key in seen_keys:
                    raise ValueError(f"duplicate trace record key {key}")
                seen_keys.add(key)
                sequence_ids.add(sequence)
                layers_seen.add(key[2])

            for name in FLOAT_ARRAYS:
                values = np.asarray(arrays[name])
                if values.dtype.kind != "f":
                    raise ValueError(
                        f"{name} must have floating dtype in {shard_spec.path}"
                    )
                numeric_values += values.size
                finite_values += int(np.count_nonzero(np.isfinite(values)))
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"nonfinite values in {name} of {shard_spec.path}")
            record_total += records

        return TraceValidation(
            shards=len(self.manifest.shards),
            records=record_total,
            sequences=len(sequence_ids),
            layers=tuple(sorted(layers_seen)),
            finite_fraction=finite_values / numeric_values if numeric_values else 1.0,
        )

    def _validate_contract(self) -> None:
        manifest = self.manifest
        if len(manifest.model_sha256) != 64 or any(
            character not in "0123456789abcdef"
            for character in manifest.model_sha256
        ):
            raise ValueError("trace model_sha256 must be 64 lowercase hex digits")

        missing_backend = [
            key for key in REQUIRED_BACKEND_FIELDS if key not in manifest.backend
        ]
        if missing_backend:
            raise ValueError(
                "trace backend contract misses: "
                + ", ".join(missing_backend)
            )
        for key in ("name", "commit", "arithmetic_contract"):
            value = manifest.backend[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"trace backend {key} must be a nonempty string")
        kernels = manifest.backend["kernel_identifiers"]
        if not isinstance(kernels, dict) or not kernels:
            raise ValueError(
                "trace backend kernel_identifiers must be a nonempty mapping"
            )
        if manifest.backend["used_for_timing"] is not False:
            raise ValueError("trace build must be declared unused for timing")
        comparison = manifest.backend["instrumented_output_match"]
        if (
            not isinstance(comparison, dict)
            or comparison.get("status") != "pass"
        ):
            raise ValueError(
                "instrumented_output_match must record a passing comparison"
            )

        missing_semantics = [
            key
            for key in REQUIRED_SEMANTICS_FIELDS
            if key not in manifest.semantics
        ]
        if missing_semantics:
            raise ValueError(
                "trace semantics contract misses: "
                + ", ".join(missing_semantics)
            )
        try:
            target = np.dtype(manifest.semantics["target_dtype"])
        except (TypeError, ValueError) as exc:
            raise ValueError("trace target_dtype is invalid") from exc
        if target not in (np.dtype(np.float16), np.dtype(np.float32)):
            raise ValueError("trace target_dtype must be float16 or float32")
        declared_dtypes = manifest.semantics["array_dtypes"]
        if not isinstance(declared_dtypes, dict):
            raise ValueError("trace array_dtypes must be a mapping")
        missing_dtypes = set(MANDATORY_ARRAYS) - declared_dtypes.keys()
        if missing_dtypes:
            raise ValueError(
                "trace array_dtypes misses: "
                + ", ".join(sorted(missing_dtypes))
            )
        tensor_semantics = manifest.semantics["tensor_semantics"]
        if not isinstance(tensor_semantics, dict):
            raise ValueError("trace tensor_semantics must be a mapping")
        missing_tensor_semantics = set(SEMANTIC_ARRAYS) - tensor_semantics.keys()
        if missing_tensor_semantics:
            raise ValueError(
                "trace tensor_semantics misses: "
                + ", ".join(sorted(missing_tensor_semantics))
            )
        for name in SEMANTIC_ARRAYS:
            value = tensor_semantics[name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"trace tensor semantics for {name} must be nonempty"
                )
        for key in (
            "routing_weight_stage",
            "gate_up_materialization",
            "swiglu_materialization",
        ):
            value = manifest.semantics[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"trace semantics {key} must be nonempty")

    def _validate_declared_dtypes(
        self, arrays: dict[str, np.ndarray], path: Path
    ) -> None:
        declared = self.manifest.semantics["array_dtypes"]
        for name in MANDATORY_ARRAYS:
            try:
                expected = np.dtype(declared[name])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid declared dtype for {name}"
                ) from exc
            if arrays[name].dtype != expected:
                raise ValueError(
                    f"{name} dtype {arrays[name].dtype} does not match "
                    f"manifest {expected} in {path}"
                )

    def _validate_shapes(
        self, arrays: dict[str, np.ndarray], records: int
    ) -> None:
        g = self.manifest.geometry
        expected = {
            "sample_id": (records,),
            "sequence_id": (records,),
            "token_position": (records,),
            "prompt_domain": (records,),
            "context_length": (records,),
            "layer": (records,),
            "x_gu": (records, g["hidden_size"]),
            "selected_experts": (records, g["experts_per_token"]),
            "routing_weights": (records, g["experts_per_token"]),
            "gate_reference": (
                records,
                g["experts_per_token"],
                g["expert_size"],
            ),
            "up_reference": (
                records,
                g["experts_per_token"],
                g["expert_size"],
            ),
            "swiglu_reference": (
                records,
                g["experts_per_token"],
                g["expert_size"],
            ),
            "down_reference": (
                records,
                g["experts_per_token"],
                g["hidden_size"],
            ),
            "aggregate_reference": (records, g["hidden_size"]),
        }
        for name, shape in expected.items():
            if arrays[name].shape != shape:
                raise ValueError(
                    f"{name} has shape {arrays[name].shape}, expected {shape}"
                )


def write_manifest(
    path: str | Path,
    *,
    model_sha256: str,
    backend: dict[str, object],
    geometry: dict[str, int],
    shards: list[TraceShard],
    semantics: dict[str, object],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": TRACE_FORMAT,
        "model_sha256": model_sha256.lower(),
        "backend": backend,
        "geometry": geometry,
        "semantics": semantics,
        "shards": [
            {
                "path": str(shard.path),
                "sha256": shard.sha256.lower(),
                "records": shard.records,
            }
            for shard in shards
        ],
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)

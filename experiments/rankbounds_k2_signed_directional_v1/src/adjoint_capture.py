"""Content-addressed inventory for genuine nominal-adjoint training records.

This module captures no model state by itself.  It authenticates a bounded
manifest whose every evidence document and numerical array is opened, hashed,
shape/dtype checked, and rebound to the pinned experiment provenance.  Gate A
and Gate B must be represented by genuine content-addressed evidence; status
strings in the manifest are not sufficient.  Missing data never becomes zero.

An accepted inventory remains Grade B nominal training evidence.  It neither
opens held-out data nor claims a certificate or a useful learned basis.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Final, Mapping

import numpy as np


MANIFEST_SCHEMA: Final[str] = "rankbounds-genuine-adjoint-capture-manifest-v1"
DATA_CLASS: Final[str] = "authenticated_genuine_nominal_adjoint_training"
EVIDENCE_GRADE: Final[str] = "GRADE_B_nominal_directional_oracle"
GATE_A_GRADE: Final[str] = "authenticated_trace_replay_vjp_gate_A"
GATE_B_GRADE: Final[str] = "GRADE_B1_exact_activation_local_oracle"
EXPECTED_SOURCE_PARENT_COMMIT: Final[str] = (
    "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
)
EXPECTED_SOURCE_EXPERIMENT_HEAD: Final[str] = (
    "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
)
EXPECTED_MODEL_SHA256: Final[str] = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
REQUIRED_ARTIFACT_LABELS: Final[frozenset[str]] = frozenset(
    {
        "model_verification",
        "trace_manifest",
        "split_manifest",
        "gate_a_trace_replay_vjp",
        "gate_b_k2_oracle",
    }
)
REQUIRED_ARRAYS: Final[frozenset[str]] = frozenset(
    {"selected_expert_ids", "routing_weights", "q", "rtq", "activation"}
)


class AdjointCaptureError(RuntimeError):
    """A required genuine adjoint input failed authentication."""


@dataclass(frozen=True)
class FileReference:
    relative_path: str
    sha256: str
    bytes: int
    dtype: str | None = None
    shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class AdjointInventoryRecord:
    sequence: str
    token_position: int
    layer: int
    projection: str
    expert: int
    candidate: int
    competitor: int
    candidate_margin: float
    selected_expert_ids: tuple[int, ...]
    routing_weights: tuple[float, ...]
    q_norm: float
    rtq_norm: float
    residual_scalar: float
    payload_sha256: str
    evidence_grade: str = EVIDENCE_GRADE


@dataclass(frozen=True)
class AdjointCaptureInventory:
    manifest_path: Path
    manifest_sha256: str
    source_parent_commit: str
    source_experiment_head: str
    new_experiment_head: str
    model_sha256: str
    trace_sha256: str
    split: str
    records: tuple[AdjointInventoryRecord, ...]
    artifact_sha256: Mapping[str, str]
    all_inputs_hashed: bool
    heldout_opened: bool
    scientific_status: str
    evidence_grade: str = EVIDENCE_GRADE


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _sha256_file(path: Path, chunk_bytes: int = 8 << 20) -> tuple[str, int]:
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise AdjointCaptureError(f"input is not a regular file: {path}")
    digest = hashlib.sha256()
    total = 0
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
            total += len(block)
    after = path.stat()
    if (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or total != after.st_size
    ):
        raise AdjointCaptureError(f"input changed while hashing: {path}")
    return digest.hexdigest(), total


def _is_reparse(stat_result: os.stat_result) -> bool:
    return bool(getattr(stat_result, "st_file_attributes", 0) & 0x400)


def _resolve_relative(root: Path, relative: object) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise AdjointCaptureError("artifact path must be a nonempty relative string")
    raw = Path(relative)
    if raw.is_absolute() or raw.drive or ".." in raw.parts:
        raise AdjointCaptureError("artifact path escapes the manifest directory")
    base = root.resolve(strict=True)
    current = base
    for part in raw.parts:
        current = current / part
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or _is_reparse(info):
            raise AdjointCaptureError(f"links/reparse points are forbidden: {relative}")
    resolved = current.resolve(strict=True)
    try:
        resolved.relative_to(base)
    except ValueError as error:
        raise AdjointCaptureError("artifact path escapes the manifest directory") from error
    return resolved


def _parse_reference(value: object, *, array: bool) -> FileReference:
    if not isinstance(value, dict):
        raise AdjointCaptureError("file reference must be a JSON object")
    required = {"relative_path", "sha256", "bytes"}
    if array:
        required |= {"dtype", "shape"}
    if set(value) != required:
        raise AdjointCaptureError(
            f"file reference fields differ from required schema: {sorted(required)}"
        )
    digest = value["sha256"]
    size = value["bytes"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise AdjointCaptureError("file SHA-256 must be lowercase hexadecimal")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise AdjointCaptureError("file byte count must be a nonnegative integer")
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    if array:
        if not isinstance(value["dtype"], str):
            raise AdjointCaptureError("array dtype must be explicit")
        dtype = value["dtype"]
        raw_shape = value["shape"]
        if (
            not isinstance(raw_shape, list)
            or not raw_shape
            or any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in raw_shape)
        ):
            raise AdjointCaptureError("array shape must contain positive integers")
        shape = tuple(raw_shape)
    return FileReference(str(value["relative_path"]), digest, size, dtype, shape)


def _open_verified_file(root: Path, reference: FileReference) -> Path:
    path = _resolve_relative(root, reference.relative_path)
    digest, size = _sha256_file(path)
    if digest != reference.sha256 or size != reference.bytes:
        raise AdjointCaptureError(f"content-address mismatch: {reference.relative_path}")
    return path


def _load_verified_array(root: Path, reference: FileReference) -> np.ndarray:
    path = _open_verified_file(root, reference)
    if path.suffix.lower() != ".npy":
        raise AdjointCaptureError("authenticated numerical arrays must be .npy files")
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise AdjointCaptureError(f"could not open array: {reference.relative_path}") from error
    if array.dtype.hasobject or array.dtype.str != reference.dtype:
        raise AdjointCaptureError(f"array dtype mismatch: {reference.relative_path}")
    if tuple(array.shape) != reference.shape:
        raise AdjointCaptureError(f"array shape mismatch: {reference.relative_path}")
    if array.dtype.kind not in "fiu":
        raise AdjointCaptureError("only numeric non-object arrays are accepted")
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        raise AdjointCaptureError(f"nonfinite array: {reference.relative_path}")
    # Copy one record's bounded arrays before the post-read content check so a
    # later file mutation cannot alter an accepted inventory row.
    result = np.array(array, copy=True)
    digest, size = _sha256_file(path)
    if digest != reference.sha256 or size != reference.bytes:
        raise AdjointCaptureError(f"array changed while opening: {reference.relative_path}")
    return result


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise AdjointCaptureError(f"invalid JSON evidence: {path}") from error
    if not isinstance(value, dict):
        raise AdjointCaptureError(f"JSON evidence must be an object: {path}")
    return value


def _require_common_binding(payload: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    for field in (
        "source_parent_commit",
        "source_experiment_head",
        "new_experiment_head",
        "model_sha256",
        "trace_sha256",
    ):
        if payload.get(field) != manifest[field]:
            raise AdjointCaptureError(f"evidence binding mismatch for {field}")
    if payload.get("data_class") != DATA_CLASS:
        raise AdjointCaptureError("evidence is not genuine adjoint-training data")
    if payload.get("heldout_opened") is not False:
        raise AdjointCaptureError("held-out evidence is not authorized")


def _validate_evidence_artifact(
    label: str, payload: Mapping[str, Any], manifest: Mapping[str, Any]
) -> None:
    _require_common_binding(payload, manifest)
    if label == "model_verification":
        if payload.get("status") != "passed" or payload.get("model_sha256") != EXPECTED_MODEL_SHA256:
            raise AdjointCaptureError("model verification evidence did not pass")
    elif label == "trace_manifest":
        if payload.get("status") != "authenticated" or payload.get("trace_sha256") != manifest["trace_sha256"]:
            raise AdjointCaptureError("trace manifest is not authenticated")
    elif label == "split_manifest":
        if payload.get("status") != "frozen" or payload.get("split") != "training":
            raise AdjointCaptureError("adjoint capture is not bound to a frozen training split")
    elif label == "gate_a_trace_replay_vjp":
        if (
            payload.get("gate") != "A"
            or payload.get("passed") is not True
            or payload.get("scientific_use_authorized") is not True
            or payload.get("evidence_grade") != GATE_A_GRADE
        ):
            raise AdjointCaptureError("authenticated Gate A evidence is missing or failed")
    elif label == "gate_b_k2_oracle":
        if (
            payload.get("gate") != "B"
            or payload.get("passed") is not True
            or payload.get("scientific_use_authorized") is not True
            or payload.get("evidence_grade") != GATE_B_GRADE
            or payload.get("containment_failures") != 0
        ):
            raise AdjointCaptureError("authenticated Gate B evidence is missing or failed")
    else:
        raise AdjointCaptureError(f"unknown required evidence label: {label}")


def _deterministic_dot(left: np.ndarray, right: np.ndarray) -> float:
    return float(math.fsum(float(a) * float(b) for a, b in zip(left, right)))


def _deterministic_norm(value: np.ndarray) -> float:
    return float(math.sqrt(math.fsum(float(item) * float(item) for item in value)))


def _same_float(left: object, right: float) -> bool:
    raw = np.asarray(left)
    if raw.dtype.kind != "f" or raw.ndim != 0:
        return False
    value = np.float64(raw)
    return bool(np.isfinite(value) and value.tobytes() == np.float64(right).tobytes())


def _validate_manifest_header(manifest: Mapping[str, Any]) -> None:
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("data_class") != DATA_CLASS:
        raise AdjointCaptureError("adjoint capture manifest schema/data class mismatch")
    if manifest.get("evidence_grade") != EVIDENCE_GRADE:
        raise AdjointCaptureError("adjoint evidence grade mismatch")
    if manifest.get("source_parent_commit") != EXPECTED_SOURCE_PARENT_COMMIT:
        raise AdjointCaptureError("source parent commit mismatch")
    if manifest.get("source_experiment_head") != EXPECTED_SOURCE_EXPERIMENT_HEAD:
        raise AdjointCaptureError("source experiment head mismatch")
    if manifest.get("model_sha256") != EXPECTED_MODEL_SHA256:
        raise AdjointCaptureError("model SHA-256 mismatch")
    if not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("new_experiment_head", ""))):
        raise AdjointCaptureError("new experiment head is not a pinned Git commit")
    if not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("trace_sha256", ""))):
        raise AdjointCaptureError("trace SHA-256 is not pinned")
    if manifest.get("split") != "training" or manifest.get("heldout_opened") is not False:
        raise AdjointCaptureError("only unopened, frozen training data is accepted")


def _record_inventory(
    root: Path,
    raw: object,
    *,
    seen_keys: set[tuple[Any, ...]],
    opened_arrays: dict[Path, str],
) -> AdjointInventoryRecord:
    if not isinstance(raw, dict):
        raise AdjointCaptureError("adjoint record must be a JSON object")
    required = {
        "sequence", "token_position", "layer", "projection", "expert",
        "candidate", "competitor", "candidate_margin", "q_norm", "rtq_norm",
        "residual_scalar", "arrays",
    }
    if set(raw) != required:
        raise AdjointCaptureError("adjoint record fields differ from the required schema")
    sequence = raw["sequence"]
    if not isinstance(sequence, str) or not sequence.strip():
        raise AdjointCaptureError("record sequence must be nonempty")
    integers: dict[str, int] = {}
    for field in ("token_position", "layer", "expert", "candidate", "competitor"):
        value = raw[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise AdjointCaptureError(f"record {field} must be an integer")
        integers[field] = value
    projection = raw["projection"]
    if projection not in ("gate", "up", "down") or integers["layer"] not in (38, 39):
        raise AdjointCaptureError("record layer/projection is outside declared scope")
    if integers["token_position"] < 0 or not 0 <= integers["expert"] < 256:
        raise AdjointCaptureError("record position/expert is out of range")
    if (
        not 0 <= integers["candidate"] < 248_320
        or not 0 <= integers["competitor"] < 248_320
        or integers["candidate"] == integers["competitor"]
    ):
        raise AdjointCaptureError("candidate/competitor identity is invalid")
    key = (
        sequence, integers["token_position"], integers["layer"], projection,
        integers["expert"], integers["candidate"], integers["competitor"],
    )
    if key in seen_keys:
        raise AdjointCaptureError("duplicate adjoint inventory record")
    seen_keys.add(key)

    arrays_raw = raw["arrays"]
    if not isinstance(arrays_raw, dict) or set(arrays_raw) != REQUIRED_ARRAYS:
        raise AdjointCaptureError("record arrays differ from the required inventory")
    references = {
        name: _parse_reference(value, array=True) for name, value in arrays_raw.items()
    }
    arrays: dict[str, np.ndarray] = {}
    for name, reference in references.items():
        opened_path = _resolve_relative(root, reference.relative_path)
        previous = opened_arrays.get(opened_path)
        if previous is not None and previous != reference.sha256:
            raise AdjointCaptureError("one array path has conflicting content addresses")
        opened_arrays[opened_path] = reference.sha256
        arrays[name] = _load_verified_array(root, reference)
    if arrays["selected_expert_ids"].dtype.str not in ("<i4", "<i8") or arrays["selected_expert_ids"].shape != (8,):
        raise AdjointCaptureError("selected expert IDs must be an integer vector of length 8")
    if arrays["routing_weights"].dtype.str != "<f8" or arrays["routing_weights"].shape != (8,):
        raise AdjointCaptureError("routing weights must be an explicit binary64 vector of length 8")
    selected = tuple(int(value) for value in arrays["selected_expert_ids"])
    weights = np.asarray(arrays["routing_weights"], dtype=np.float64)
    if len(set(selected)) != 8 or any(value < 0 or value >= 256 for value in selected):
        raise AdjointCaptureError("selected expert route is invalid")
    if integers["expert"] not in selected or np.any(weights <= 0.0):
        raise AdjointCaptureError("record expert/route weight is not authenticated")
    q_width, input_width = ((2048, 512) if projection == "down" else (512, 2048))
    for name, width in (("q", q_width), ("rtq", input_width), ("activation", input_width)):
        if arrays[name].dtype.str != "<f8" or arrays[name].shape != (width,):
            raise AdjointCaptureError(
                f"{name} must be explicit binary64 with authenticated model geometry"
            )
    q = np.asarray(arrays["q"], dtype=np.float64)
    rtq = np.asarray(arrays["rtq"], dtype=np.float64)
    activation = np.asarray(arrays["activation"], dtype=np.float64)
    q_norm = _deterministic_norm(q)
    rtq_norm = _deterministic_norm(rtq)
    route_index = selected.index(integers["expert"])
    residual_scalar = float(weights[route_index]) * _deterministic_dot(rtq, activation)
    if not _same_float(raw["q_norm"], q_norm) or not _same_float(raw["rtq_norm"], rtq_norm):
        raise AdjointCaptureError("declared adjoint norm differs from authenticated arrays")
    if not _same_float(raw["residual_scalar"], residual_scalar):
        raise AdjointCaptureError("declared residual scalar differs from authenticated arrays")
    if not _same_float(raw["candidate_margin"], float(np.float64(raw["candidate_margin"]))):
        raise AdjointCaptureError("candidate margin must be a finite binary64 scalar")
    payload_binding = hashlib.sha256(
        _canonical_bytes(
            {
                "key": key,
                "arrays": {name: references[name].sha256 for name in sorted(references)},
            }
        )
    ).hexdigest()
    return AdjointInventoryRecord(
        sequence=sequence,
        token_position=integers["token_position"],
        layer=integers["layer"],
        projection=projection,
        expert=integers["expert"],
        candidate=integers["candidate"],
        competitor=integers["competitor"],
        candidate_margin=float(raw["candidate_margin"]),
        selected_expert_ids=selected,
        routing_weights=tuple(float(value) for value in weights),
        q_norm=q_norm,
        rtq_norm=rtq_norm,
        residual_scalar=residual_scalar,
        payload_sha256=payload_binding,
    )


def authenticate_adjoint_capture_manifest(
    manifest_path: Path, *, max_records: int = 4096
) -> AdjointCaptureInventory:
    """Open and authenticate a bounded genuine adjoint-training inventory."""

    path = Path(manifest_path).resolve(strict=True)
    if path.is_symlink() or _is_reparse(path.lstat()):
        raise AdjointCaptureError("manifest links/reparse points are forbidden")
    if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records <= 0:
        raise ValueError("max_records must be a positive integer")
    manifest_sha, _ = _sha256_file(path)
    manifest = _read_json(path)
    _validate_manifest_header(manifest)
    root = path.parent
    artifacts_raw = manifest.get("artifacts")
    if not isinstance(artifacts_raw, dict) or set(artifacts_raw) != REQUIRED_ARTIFACT_LABELS:
        raise AdjointCaptureError("required genuine evidence artifact set is incomplete")
    artifact_hashes: dict[str, str] = {}
    artifact_paths: dict[str, Path] = {}
    for label in sorted(REQUIRED_ARTIFACT_LABELS):
        reference = _parse_reference(artifacts_raw[label], array=False)
        artifact_path = _open_verified_file(root, reference)
        artifact_hashes[label] = reference.sha256
        artifact_paths[label] = artifact_path
        _validate_evidence_artifact(label, _read_json(artifact_path), manifest)
    records_raw = manifest.get("records")
    if not isinstance(records_raw, list) or not records_raw:
        raise AdjointCaptureError("at least one genuine adjoint record is required")
    if len(records_raw) > max_records:
        raise AdjointCaptureError("adjoint record materialization limit exceeded")
    seen_keys: set[tuple[Any, ...]] = set()
    opened_arrays: dict[Path, str] = {}
    records = tuple(
        _record_inventory(
            root, raw, seen_keys=seen_keys, opened_arrays=opened_arrays
        )
        for raw in records_raw
    )
    # Rehash every semantic evidence document after all numerical records were
    # read, closing the time-of-check/time-of-use window for the full inventory.
    for label, artifact_path in artifact_paths.items():
        digest, _ = _sha256_file(artifact_path)
        if digest != artifact_hashes[label]:
            raise AdjointCaptureError(f"evidence changed during inventory: {label}")
    for array_path, expected_digest in opened_arrays.items():
        if _sha256_file(array_path)[0] != expected_digest:
            raise AdjointCaptureError(f"numerical input changed during inventory: {array_path.name}")
    final_manifest_sha, _ = _sha256_file(path)
    if final_manifest_sha != manifest_sha:
        raise AdjointCaptureError("manifest changed during authentication")
    return AdjointCaptureInventory(
        manifest_path=path,
        manifest_sha256=manifest_sha,
        source_parent_commit=manifest["source_parent_commit"],
        source_experiment_head=manifest["source_experiment_head"],
        new_experiment_head=manifest["new_experiment_head"],
        model_sha256=manifest["model_sha256"],
        trace_sha256=manifest["trace_sha256"],
        split="training",
        records=records,
        artifact_sha256=artifact_hashes,
        all_inputs_hashed=True,
        heldout_opened=False,
        scientific_status="authenticated_training_inventory_only_not_a_certificate",
    )


__all__ = [
    "AdjointCaptureError",
    "AdjointCaptureInventory",
    "AdjointInventoryRecord",
    "DATA_CLASS",
    "EVIDENCE_GRADE",
    "EXPECTED_MODEL_SHA256",
    "EXPECTED_SOURCE_EXPERIMENT_HEAD",
    "EXPECTED_SOURCE_PARENT_COMMIT",
    "FileReference",
    "GATE_A_GRADE",
    "GATE_B_GRADE",
    "MANIFEST_SCHEMA",
    "REQUIRED_ARRAYS",
    "REQUIRED_ARTIFACT_LABELS",
    "authenticate_adjoint_capture_manifest",
]

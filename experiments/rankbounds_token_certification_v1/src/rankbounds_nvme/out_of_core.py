"""Bounded-memory trace indexing, projection loading, and resumable evaluation.

The evaluator is intentionally policy-light.  A scientific callback receives
one source-derived expert projection, one matching activation occurrence, and
the complete cumulative-rank grid.  It must return a JSON-compatible summary;
the projection arrays cannot be persisted in the checkpoint.  This makes the
matrix lifetime explicit and permits synthetic tests without pretending those
fixtures are genuine Qwen evidence.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from typing import Any, Callable, ContextManager, Iterable, Iterator, Mapping, Protocol

import numpy as np

from .codecs import Q8FP2Codec, apply_scales, get_codec
from .q8_store import Q8Store


INDEX_FORMAT = "rankbounds-trace-occurrence-index-v1"
CHECKPOINT_FORMAT = "rankbounds-out-of-core-checkpoint-v1"
PROJECTION_ORDER = {"gate": 0, "up": 1, "down": 2}


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    """Convert scientific scalar summaries into strict JSON values."""

    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("checkpoint results must not contain NaN or infinity")
        return value
    if hasattr(value, "__dataclass_fields__"):
        return _jsonable(asdict(value))
    raise TypeError(f"value of type {type(value).__name__} is not JSON-compatible")


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            _jsonable(value),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _trace_text(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    return str(value)


def _atomic_write(path: Path, payload: bytes) -> None:
    """Write and fsync a sibling temporary file before atomic replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".tmp.", dir=path.parent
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


@dataclass(frozen=True)
class GroupKey:
    layer: int
    projection: str
    expert: int

    def __post_init__(self) -> None:
        if isinstance(self.layer, bool) or self.layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        if self.projection not in PROJECTION_ORDER:
            raise ValueError("projection must be gate, up, or down")
        if isinstance(self.expert, bool) or self.expert < 0:
            raise ValueError("expert must be a nonnegative integer")

    @property
    def checkpoint_key(self) -> str:
        return f"{self.layer:03d}:{self.projection}:{self.expert:04d}"

    @property
    def filename(self) -> str:
        return (
            f"group-L{self.layer:03d}-{self.projection}-E{self.expert:04d}.json"
        )

    @property
    def sort_key(self) -> tuple[int, int, int]:
        return self.layer, PROJECTION_ORDER[self.projection], self.expert

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, GroupKey):
            return NotImplemented
        return self.sort_key < other.sort_key

    def as_dict(self) -> dict[str, object]:
        return {
            "layer": self.layer,
            "projection": self.projection,
            "expert": self.expert,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "GroupKey":
        return cls(
            layer=int(raw["layer"]),
            projection=str(raw["projection"]),
            expert=int(raw["expert"]),
        )


@dataclass(frozen=True)
class OccurrenceRef:
    """Small pointer from a projection group to one trace activation."""

    group: GroupKey
    shard_path: Path
    shard_ordinal: int
    record_index: int
    active_slot: int
    sample_id: str
    sequence_id: str
    token_position: int
    prompt_domain: str
    context_length: int
    routing_weight: float

    @property
    def sort_key(self) -> tuple[str, int, int, int, int]:
        return (
            self.sequence_id,
            self.token_position,
            self.shard_ordinal,
            self.record_index,
            self.active_slot,
        )

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["group"] = self.group.as_dict()
        result["shard_path"] = str(self.shard_path)
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "OccurrenceRef":
        return cls(
            group=GroupKey.from_dict(raw["group"]),  # type: ignore[arg-type]
            shard_path=Path(str(raw["shard_path"])),
            shard_ordinal=int(raw["shard_ordinal"]),
            record_index=int(raw["record_index"]),
            active_slot=int(raw["active_slot"]),
            sample_id=str(raw["sample_id"]),
            sequence_id=str(raw["sequence_id"]),
            token_position=int(raw["token_position"]),
            prompt_domain=str(raw["prompt_domain"]),
            context_length=int(raw["context_length"]),
            routing_weight=float(raw["routing_weight"]),
        )


@dataclass(frozen=True)
class LoadedOccurrence:
    reference: OccurrenceRef
    activation: np.ndarray


class _TraceDatasetLike(Protocol):
    manifest: Any

    def iter_shards(self) -> Iterator[dict[str, np.ndarray]]: ...


class TraceOccurrenceIndex:
    """Projection/expert occurrence pointers with stable scientific ordering."""

    def __init__(
        self,
        groups: Mapping[GroupKey, Iterable[OccurrenceRef]],
        *,
        trace_manifest_sha256: str | None,
    ) -> None:
        normalized: dict[GroupKey, tuple[OccurrenceRef, ...]] = {}
        for key, values in groups.items():
            refs = tuple(sorted(values, key=lambda item: item.sort_key))
            if any(item.group != key for item in refs):
                raise ValueError("occurrence stored under the wrong group key")
            normalized[key] = refs
        self._groups = normalized
        self.trace_manifest_sha256 = trace_manifest_sha256

    @classmethod
    def build(
        cls,
        dataset: _TraceDatasetLike,
        *,
        projections: Iterable[str] = ("gate", "up", "down"),
    ) -> "TraceOccurrenceIndex":
        """Build the compact pointer index one immutable trace shard at a time."""

        selected_projections = tuple(projections)
        if not selected_projections:
            raise ValueError("at least one projection is required")
        if len(set(selected_projections)) != len(selected_projections):
            raise ValueError("projections must be unique")
        if any(item not in PROJECTION_ORDER for item in selected_projections):
            raise ValueError("projections must contain only gate, up, and down")

        shard_specs = tuple(dataset.manifest.shards)
        groups: dict[GroupKey, list[OccurrenceRef]] = {}
        shard_count = 0
        seen_record_keys: set[tuple[str, int, int]] = set()
        for shard_ordinal, (shard, arrays) in enumerate(
            zip(shard_specs, dataset.iter_shards(), strict=True)
        ):
            shard_count += 1
            required = {
                "sample_id",
                "sequence_id",
                "token_position",
                "prompt_domain",
                "context_length",
                "layer",
                "selected_experts",
                "routing_weights",
                "x_gu",
            }
            if "down" in selected_projections:
                required.add("x_down")
            missing = required - arrays.keys()
            if missing:
                raise ValueError(
                    f"trace shard misses index arrays: {sorted(missing)}"
                )

            experts = np.asarray(arrays["selected_experts"])
            weights = np.asarray(arrays["routing_weights"])
            if experts.ndim != 2 or weights.shape != experts.shape:
                raise ValueError(
                    "selected_experts and routing_weights must have equal "
                    "two-dimensional shapes"
                )
            if experts.dtype.kind not in "iu":
                raise ValueError("selected_experts must have integer dtype")
            if weights.dtype.kind != "f" or not np.all(np.isfinite(weights)):
                raise ValueError("routing_weights must be finite floating point")
            if np.any(weights < 0):
                raise ValueError("routing_weights must be nonnegative")
            records, active_experts = experts.shape
            for name in (
                "sample_id",
                "sequence_id",
                "token_position",
                "prompt_domain",
                "context_length",
                "layer",
                "x_gu",
            ):
                if np.asarray(arrays[name]).shape[0] != records:
                    raise ValueError(f"{name} has an inconsistent record count")
            if np.asarray(arrays["x_gu"]).ndim != 2:
                raise ValueError("x_gu must have shape [record, hidden width]")
            if "down" in selected_projections:
                down = np.asarray(arrays["x_down"])
                if down.ndim != 3 or down.shape[:2] != (
                    records,
                    active_experts,
                ):
                    raise ValueError(
                        "x_down must have shape [record, selected expert, width]"
                    )
            shard_path = Path(shard.path).resolve()

            for record in range(records):
                layer = int(arrays["layer"][record])
                sequence_id = _trace_text(
                    arrays["sequence_id"][record]
                )
                token_position = int(arrays["token_position"][record])
                if layer < 0 or token_position < 0:
                    raise ValueError(
                        "layer and token_position must be nonnegative"
                    )
                record_key = (sequence_id, token_position, layer)
                if record_key in seen_record_keys:
                    raise ValueError(
                        f"duplicate trace record key {record_key}"
                    )
                seen_record_keys.add(record_key)
                row_experts = experts[record]
                if np.any(row_experts < 0):
                    raise ValueError("expert IDs must be nonnegative")
                if np.unique(row_experts).size != active_experts:
                    raise ValueError(
                        "selected experts must be unique within each record"
                    )
                for slot in range(active_experts):
                    expert = int(experts[record, slot])
                    common = {
                        "shard_path": shard_path,
                        "shard_ordinal": shard_ordinal,
                        "record_index": record,
                        "active_slot": slot,
                        "sample_id": _trace_text(
                            arrays["sample_id"][record]
                        ),
                        "sequence_id": sequence_id,
                        "token_position": token_position,
                        "prompt_domain": _trace_text(
                            arrays["prompt_domain"][record]
                        ),
                        "context_length": int(arrays["context_length"][record]),
                        "routing_weight": float(weights[record, slot]),
                    }
                    for projection in selected_projections:
                        key = GroupKey(layer, projection, expert)
                        groups.setdefault(key, []).append(
                            OccurrenceRef(group=key, **common)
                        )
        if shard_count != len(shard_specs):
            raise ValueError("trace shard iterator length differs from manifest")

        manifest_path = getattr(dataset.manifest, "path", None)
        manifest_hash = (
            _sha256_file(Path(manifest_path))
            if manifest_path is not None and Path(manifest_path).is_file()
            else None
        )
        return cls(groups, trace_manifest_sha256=manifest_hash)

    @property
    def group_keys(self) -> tuple[GroupKey, ...]:
        return tuple(sorted(self._groups, key=lambda item: item.sort_key))

    @property
    def group_count(self) -> int:
        return len(self._groups)

    @property
    def occurrence_count(self) -> int:
        return sum(len(items) for items in self._groups.values())

    def references(self, key: GroupKey) -> tuple[OccurrenceRef, ...]:
        try:
            return self._groups[key]
        except KeyError as exc:
            raise KeyError(f"group is not present in trace index: {key}") from exc

    def iter_occurrences(self, key: GroupKey) -> Iterator[LoadedOccurrence]:
        """Load raw-dtype activations while keeping at most one shard array open."""

        current_path: Path | None = None
        archive: Any = None
        x_gu: np.ndarray | None = None
        x_down: np.ndarray | None = None
        try:
            for reference in self.references(key):
                if current_path != reference.shard_path:
                    if archive is not None:
                        archive.close()
                    archive = np.load(reference.shard_path, allow_pickle=False)
                    current_path = reference.shard_path
                    if key.projection in ("gate", "up"):
                        if "x_gu" not in archive:
                            raise ValueError(f"x_gu missing from {current_path}")
                        x_gu = np.asarray(archive["x_gu"])
                        x_down = None
                    else:
                        if "x_down" not in archive:
                            raise ValueError(f"x_down missing from {current_path}")
                        x_down = np.asarray(archive["x_down"])
                        x_gu = None
                if key.projection in ("gate", "up"):
                    assert x_gu is not None
                    activation = np.array(
                        x_gu[reference.record_index], copy=True
                    )
                else:
                    assert x_down is not None
                    activation = np.array(
                        x_down[
                            reference.record_index,
                            reference.active_slot,
                        ],
                        copy=True,
                    )
                activation.flags.writeable = False
                yield LoadedOccurrence(reference, activation)
        finally:
            if archive is not None:
                archive.close()

    def save(self, path: str | os.PathLike[str]) -> None:
        destination = Path(path)
        payload = {
            "format": INDEX_FORMAT,
            "trace_manifest_sha256": self.trace_manifest_sha256,
            "groups": [
                {
                    "key": key.as_dict(),
                    "occurrences": [
                        item.as_dict() for item in self.references(key)
                    ],
                }
                for key in self.group_keys
            ],
        }
        _atomic_write(destination, _canonical_json_bytes(payload))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "TraceOccurrenceIndex":
        source = Path(path)
        raw = json.loads(source.read_text(encoding="utf-8"))
        if raw.get("format") != INDEX_FORMAT:
            raise ValueError(f"unsupported trace occurrence index: {source}")
        groups: dict[GroupKey, tuple[OccurrenceRef, ...]] = {}
        for item in raw.get("groups", []):
            key = GroupKey.from_dict(item["key"])
            if key in groups:
                raise ValueError(f"duplicate group in trace index: {key}")
            groups[key] = tuple(
                OccurrenceRef.from_dict(ref)
                for ref in item.get("occurrences", [])
            )
        return cls(
            groups,
            trace_manifest_sha256=raw.get("trace_manifest_sha256"),
        )


@dataclass(frozen=True)
class ProjectionGroup:
    """One source-preserving Q8 expert projection and its selected split."""

    key: GroupKey
    codec: str
    metadata: dict[str, Any]
    source_codes: np.ndarray
    source_scale_bits: np.ndarray
    authoritative: np.ndarray
    base: np.ndarray
    residual: np.ndarray

    @property
    def output_size(self) -> int:
        return int(self.authoritative.shape[0])

    @property
    def input_size(self) -> int:
        return int(self.authoritative.shape[1])


@contextmanager
def open_q8_projection_group(
    store: Q8Store,
    key: GroupKey,
    *,
    codec: str | Q8FP2Codec = "high2_centered",
) -> Iterator[ProjectionGroup]:
    """Map and derive exactly one expert projection from the read-only GGUF."""

    selected = get_codec(codec) if isinstance(codec, str) else codec
    routed = store.routed_tensor(key.layer, key.projection)
    with store.expert(routed, key.expert) as view:
        codes = np.asarray(view.codes)
        scale_bits = np.asarray(view.scale_bits)
        if codes.flags.writeable or scale_bits.flags.writeable:
            raise RuntimeError("authoritative Q8 source mapping is unexpectedly writable")
        split = selected.split_codes(codes)
        scaled = apply_scales(
            split,
            view.scales(dtype=np.float64),
            codes,
        )
        shape = (view.output_size, view.input_size)
        authoritative = scaled.source.reshape(shape)
        base = scaled.base.reshape(shape)
        residual = scaled.residual.reshape(shape)
        del split, scaled
        for array in (authoritative, base, residual):
            array.flags.writeable = False
        yield ProjectionGroup(
            key=key,
            codec=selected.name,
            metadata=store.tensor_metadata(
                key.layer, key.expert, key.projection
            ),
            source_codes=codes,
            source_scale_bits=scale_bits,
            authoritative=authoritative,
            base=base,
            residual=residual,
        )


@dataclass(frozen=True)
class ResourceSnapshot:
    captured_unix_ns: int
    process_id: int
    working_set_bytes: int | None
    peak_working_set_bytes: int | None
    committed_virtual_bytes: int | None
    peak_committed_virtual_bytes: int | None
    system_available_bytes: int | None
    system_total_bytes: int | None
    page_fault_count: int | None
    process_io_read_bytes: int | None
    process_io_write_bytes: int | None
    process_cpu_seconds: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ResourceDelta:
    elapsed_seconds: float
    page_faults: int | None
    process_io_read_bytes: int | None
    process_io_write_bytes: int | None
    working_set_change_bytes: int | None

    @classmethod
    def between(
        cls, before: ResourceSnapshot, after: ResourceSnapshot
    ) -> "ResourceDelta":
        def difference(
            first: int | None, second: int | None
        ) -> int | None:
            return None if first is None or second is None else second - first

        return cls(
            elapsed_seconds=max(
                0.0,
                (after.captured_unix_ns - before.captured_unix_ns) / 1e9,
            ),
            page_faults=difference(
                before.page_fault_count, after.page_fault_count
            ),
            process_io_read_bytes=difference(
                before.process_io_read_bytes,
                after.process_io_read_bytes,
            ),
            process_io_write_bytes=difference(
                before.process_io_write_bytes,
                after.process_io_write_bytes,
            ),
            working_set_change_bytes=difference(
                before.working_set_bytes, after.working_set_bytes
            ),
        )

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class ResourceSampler:
    """Best-effort stdlib/ctypes process and system resource sampler.

    On Windows, process I/O byte counters are OS process transfer counters.
    They include cached I/O and therefore are recorded as observed process I/O,
    not claimed to be physical NVMe bytes.
    """

    def sample(self) -> ResourceSnapshot:
        values = (
            self._sample_windows()
            if platform.system() == "Windows"
            else self._sample_portable()
        )
        return ResourceSnapshot(
            captured_unix_ns=time.time_ns(),
            process_id=os.getpid(),
            process_cpu_seconds=time.process_time(),
            **values,
        )

    @staticmethod
    def _empty_values() -> dict[str, int | None]:
        return {
            "working_set_bytes": None,
            "peak_working_set_bytes": None,
            "committed_virtual_bytes": None,
            "peak_committed_virtual_bytes": None,
            "system_available_bytes": None,
            "system_total_bytes": None,
            "page_fault_count": None,
            "process_io_read_bytes": None,
            "process_io_write_bytes": None,
        }

    def _sample_windows(self) -> dict[str, int | None]:
        values = self._empty_values()
        try:
            from ctypes import wintypes

            size_t = ctypes.c_size_t

            class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", size_t),
                    ("WorkingSetSize", size_t),
                    ("QuotaPeakPagedPoolUsage", size_t),
                    ("QuotaPagedPoolUsage", size_t),
                    ("QuotaPeakNonPagedPoolUsage", size_t),
                    ("QuotaNonPagedPoolUsage", size_t),
                    ("PagefileUsage", size_t),
                    ("PeakPagefileUsage", size_t),
                    ("PrivateUsage", size_t),
                ]

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_ulonglong),
                    ("WriteOperationCount", ctypes.c_ulonglong),
                    ("OtherOperationCount", ctypes.c_ulonglong),
                    ("ReadTransferCount", ctypes.c_ulonglong),
                    ("WriteTransferCount", ctypes.c_ulonglong),
                    ("OtherTransferCount", ctypes.c_ulonglong),
                ]

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.argtypes = []
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            process = kernel32.GetCurrentProcess()

            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(counters)
            get_memory = getattr(
                kernel32,
                "K32GetProcessMemoryInfo",
                ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo,
            )
            get_memory.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
                wintypes.DWORD,
            ]
            get_memory.restype = wintypes.BOOL
            if get_memory(
                process,
                ctypes.byref(counters),
                counters.cb,
            ):
                values.update(
                    {
                        "working_set_bytes": int(counters.WorkingSetSize),
                        "peak_working_set_bytes": int(
                            counters.PeakWorkingSetSize
                        ),
                        "committed_virtual_bytes": int(
                            counters.PrivateUsage
                        ),
                        "peak_committed_virtual_bytes": int(
                            counters.PeakPagefileUsage
                        ),
                        "page_fault_count": int(counters.PageFaultCount),
                    }
                )

            io = IO_COUNTERS()
            kernel32.GetProcessIoCounters.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(IO_COUNTERS),
            ]
            kernel32.GetProcessIoCounters.restype = wintypes.BOOL
            if kernel32.GetProcessIoCounters(process, ctypes.byref(io)):
                values.update(
                    {
                        "process_io_read_bytes": int(io.ReadTransferCount),
                        "process_io_write_bytes": int(io.WriteTransferCount),
                    }
                )

            memory = MEMORYSTATUSEX()
            memory.dwLength = ctypes.sizeof(memory)
            kernel32.GlobalMemoryStatusEx.argtypes = [
                ctypes.POINTER(MEMORYSTATUSEX)
            ]
            kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
            if kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
                values.update(
                    {
                        "system_available_bytes": int(memory.ullAvailPhys),
                        "system_total_bytes": int(memory.ullTotalPhys),
                    }
                )
        except (AttributeError, OSError):
            pass
        return values

    def _sample_portable(self) -> dict[str, int | None]:
        values = self._empty_values()
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            multiplier = 1 if platform.system() == "Darwin" else 1024
            values["peak_working_set_bytes"] = int(usage.ru_maxrss * multiplier)
            values["page_fault_count"] = int(usage.ru_majflt + usage.ru_minflt)
        except (ImportError, ValueError):
            pass
        if Path("/proc/self/statm").is_file():
            try:
                fields = Path("/proc/self/statm").read_text(
                    encoding="ascii"
                ).split()
                page_size = os.sysconf("SC_PAGE_SIZE")
                values["committed_virtual_bytes"] = int(fields[0]) * page_size
                values["working_set_bytes"] = int(fields[1]) * page_size
            except (OSError, ValueError, IndexError):
                pass
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            physical_pages = os.sysconf("SC_PHYS_PAGES")
            available_pages = os.sysconf("SC_AVPHYS_PAGES")
            values["system_total_bytes"] = page_size * physical_pages
            values["system_available_bytes"] = page_size * available_pages
        except (AttributeError, OSError, ValueError):
            pass
        return values


class ResourceBudgetExceeded(RuntimeError):
    def __init__(
        self,
        reason: str,
        *,
        snapshot: ResourceSnapshot,
        last_completed_group: GroupKey | None,
        resume_command: str | None,
    ) -> None:
        self.reason = reason
        self.snapshot = snapshot
        self.last_completed_group = last_completed_group
        self.resume_command = resume_command
        suffix = (
            ""
            if not resume_command
            else f" Resume with: {resume_command}"
        )
        super().__init__(reason + suffix)


@dataclass
class MemoryGuard:
    """Conservative clean-stop thresholds checked at group boundaries."""

    working_set_budget_bytes: int = 22 * 1024**3
    minimum_system_available_bytes: int = 6 * 1024**3
    maximum_page_faults_per_group: int | None = None

    def __post_init__(self) -> None:
        if self.working_set_budget_bytes <= 0:
            raise ValueError("working_set_budget_bytes must be positive")
        if self.minimum_system_available_bytes < 0:
            raise ValueError(
                "minimum_system_available_bytes must be nonnegative"
            )
        if (
            self.maximum_page_faults_per_group is not None
            and self.maximum_page_faults_per_group < 0
        ):
            raise ValueError(
                "maximum_page_faults_per_group must be nonnegative"
            )

    def enforce(
        self,
        snapshot: ResourceSnapshot,
        *,
        delta: ResourceDelta | None = None,
        last_completed_group: GroupKey | None = None,
        resume_command: str | None = None,
    ) -> None:
        reasons: list[str] = []
        if (
            snapshot.working_set_bytes is not None
            and snapshot.working_set_bytes > self.working_set_budget_bytes
        ):
            reasons.append(
                "process working set "
                f"{snapshot.working_set_bytes} exceeds budget "
                f"{self.working_set_budget_bytes}"
            )
        if (
            snapshot.system_available_bytes is not None
            and snapshot.system_available_bytes
            < self.minimum_system_available_bytes
        ):
            reasons.append(
                "system available RAM "
                f"{snapshot.system_available_bytes} is below floor "
                f"{self.minimum_system_available_bytes}"
            )
        if (
            delta is not None
            and delta.page_faults is not None
            and self.maximum_page_faults_per_group is not None
            and delta.page_faults > self.maximum_page_faults_per_group
        ):
            reasons.append(
                f"group page faults {delta.page_faults} exceed threshold "
                f"{self.maximum_page_faults_per_group}"
            )
        if reasons:
            raise ResourceBudgetExceeded(
                "; ".join(reasons),
                snapshot=snapshot,
                last_completed_group=last_completed_group,
                resume_command=resume_command,
            )


class AtomicCheckpointManifest:
    """Atomic group result commits keyed by layer/projection/expert."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        run_fingerprint: str,
    ) -> None:
        if not run_fingerprint:
            raise ValueError("run_fingerprint must be nonempty")
        self.path = Path(path).resolve()
        self.result_directory = (
            self.path.parent / f"{self.path.stem}_groups"
        ).resolve()
        self.run_fingerprint = run_fingerprint
        if self.path.exists():
            self._payload = self._read_manifest()
            if self._payload.get("run_fingerprint") != run_fingerprint:
                raise ValueError(
                    "checkpoint run fingerprint does not match requested run"
                )
        else:
            self._payload = {
                "format": CHECKPOINT_FORMAT,
                "run_fingerprint": run_fingerprint,
                "completed": {},
            }
            _atomic_write(self.path, _canonical_json_bytes(self._payload))

    def _read_manifest(self) -> dict[str, Any]:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if raw.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"unsupported checkpoint format: {self.path}")
        if not isinstance(raw.get("completed"), dict):
            raise ValueError("checkpoint completed field must be a mapping")
        return raw

    @property
    def completed_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._payload["completed"]))

    def is_complete(self, key: GroupKey) -> bool:
        return key.checkpoint_key in self._payload["completed"]

    def _result_path(self, entry: Mapping[str, object]) -> Path:
        result = (self.path.parent / str(entry["result_path"])).resolve()
        try:
            result.relative_to(self.result_directory)
        except ValueError as exc:
            raise ValueError("checkpoint result path escapes result directory") from exc
        return result

    def load_group(self, key: GroupKey) -> dict[str, Any]:
        try:
            entry = self._payload["completed"][key.checkpoint_key]
        except KeyError as exc:
            raise KeyError(f"group is not checkpointed: {key}") from exc
        result_path = self._result_path(entry)
        if not result_path.is_file():
            raise FileNotFoundError(result_path)
        if _sha256_file(result_path) != entry["sha256"]:
            raise ValueError(f"checkpoint result checksum mismatch: {result_path}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if GroupKey.from_dict(result["group"]) != key:
            raise ValueError("checkpoint result contains the wrong group key")
        return result

    def commit_group(
        self,
        key: GroupKey,
        result: Mapping[str, Any],
    ) -> dict[str, Any]:
        normalized = _jsonable(result)
        if not isinstance(normalized, dict):
            raise TypeError("group result must be a mapping")
        normalized["group"] = key.as_dict()
        result_bytes = _canonical_json_bytes(normalized)
        digest = hashlib.sha256(result_bytes).hexdigest()

        if self.is_complete(key):
            current = self.load_group(key)
            if hashlib.sha256(_canonical_json_bytes(current)).hexdigest() != digest:
                raise ValueError(
                    f"completed group {key.checkpoint_key} has different results"
                )
            return current

        result_path = self.result_directory / key.filename
        _atomic_write(result_path, result_bytes)
        relative_path = result_path.relative_to(self.path.parent)
        updated = json.loads(json.dumps(self._payload))
        updated["completed"][key.checkpoint_key] = {
            "layer": key.layer,
            "projection": key.projection,
            "expert": key.expert,
            "result_path": str(relative_path),
            "sha256": digest,
        }
        _atomic_write(self.path, _canonical_json_bytes(updated))
        self._payload = updated
        return normalized


class GroupLoader(Protocol):
    def __call__(self, key: GroupKey) -> ContextManager[Any]: ...


class OccurrenceEvaluator(Protocol):
    def __call__(
        self,
        projection_group: Any,
        occurrence: LoadedOccurrence,
        ranks: tuple[int, ...],
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class EvaluationRun:
    group_results: tuple[dict[str, Any], ...]
    newly_completed_groups: int
    skipped_completed_groups: int
    complete: bool
    resume_command: str | None

    def scientific_result_map(self) -> dict[str, dict[str, Any]]:
        """Return deterministic science fields, excluding operational samples."""

        return {
            GroupKey.from_dict(item["group"]).checkpoint_key: {
                key: value
                for key, value in item.items()
                if key != "resource_usage"
            }
            for item in self.group_results
        }


def _evaluate_one_group(
    *,
    key: GroupKey,
    index: TraceOccurrenceIndex,
    ranks: tuple[int, ...],
    group_loader: GroupLoader,
    evaluator: OccurrenceEvaluator,
) -> dict[str, Any]:
    occurrence_results: list[dict[str, Any]] = []
    with group_loader(key) as projection_group:
        loaded_key = getattr(projection_group, "key", key)
        if loaded_key != key:
            raise ValueError("group loader returned a different projection key")
        for occurrence in index.iter_occurrences(key):
            evaluated = _jsonable(
                evaluator(projection_group, occurrence, ranks)
            )
            if not isinstance(evaluated, dict):
                raise TypeError("occurrence evaluator must return a mapping")
            reference = occurrence.reference
            occurrence_results.append(
                {
                    "sample_id": reference.sample_id,
                    "sequence_id": reference.sequence_id,
                    "token_position": reference.token_position,
                    "context_length": reference.context_length,
                    "prompt_domain": reference.prompt_domain,
                    "active_slot": reference.active_slot,
                    "routing_weight": reference.routing_weight,
                    "rank_results": evaluated,
                }
            )
    return {
        "group": key.as_dict(),
        "ranks": list(ranks),
        "occurrence_count": len(occurrence_results),
        "occurrences": occurrence_results,
    }


def run_out_of_core_evaluation(
    *,
    index: TraceOccurrenceIndex,
    ranks: Iterable[int],
    checkpoint: AtomicCheckpointManifest,
    group_loader: GroupLoader,
    evaluator: OccurrenceEvaluator,
    memory_guard: MemoryGuard | None = None,
    resource_sampler: ResourceSampler | None = None,
    resume_command: str | None = None,
    max_new_groups: int | None = None,
) -> EvaluationRun:
    """Evaluate groups in order, atomically checkpointing every completed group.

    A group loader is entered exactly once for each non-checkpointed group.
    Every requested rank is passed to the callback together, so a caller can
    reuse its coefficients/tail state without reloading the matrix.
    """

    rank_grid = tuple(int(rank) for rank in ranks)
    if not rank_grid:
        raise ValueError("rank grid must not be empty")
    if any(rank < 0 for rank in rank_grid):
        raise ValueError("ranks must be nonnegative")
    if tuple(sorted(set(rank_grid))) != rank_grid:
        raise ValueError("ranks must be strictly increasing and unique")
    if max_new_groups is not None and max_new_groups < 0:
        raise ValueError("max_new_groups must be nonnegative")

    sampler = ResourceSampler() if resource_sampler is None else resource_sampler
    completed_results: dict[GroupKey, dict[str, Any]] = {}
    newly_completed = 0
    skipped = 0
    stopped_early = False
    last_completed: GroupKey | None = None

    for key in index.group_keys:
        if checkpoint.is_complete(key):
            completed_results[key] = checkpoint.load_group(key)
            skipped += 1
            last_completed = key
            continue
        if (
            max_new_groups is not None
            and newly_completed >= max_new_groups
        ):
            stopped_early = True
            break

        before = sampler.sample()
        if memory_guard is not None:
            memory_guard.enforce(
                before,
                last_completed_group=last_completed,
                resume_command=resume_command,
            )

        scientific_result = _evaluate_one_group(
            key=key,
            index=index,
            ranks=rank_grid,
            group_loader=group_loader,
            evaluator=evaluator,
        )
        after = sampler.sample()
        delta = ResourceDelta.between(before, after)
        scientific_result["resource_usage"] = {
            "before": before.as_dict(),
            "after": after.as_dict(),
            "delta": delta.as_dict(),
            "timing_label": "low_memory_nvme_experiment_timing",
            "process_io_note": (
                "OS process transfer counters; not asserted to be physical "
                "NVMe bytes"
            ),
        }
        committed = checkpoint.commit_group(key, scientific_result)
        completed_results[key] = committed
        newly_completed += 1
        last_completed = key

        if memory_guard is not None:
            memory_guard.enforce(
                after,
                delta=delta,
                last_completed_group=last_completed,
                resume_command=resume_command,
            )

    all_expected_complete = all(
        checkpoint.is_complete(key) for key in index.group_keys
    )
    return EvaluationRun(
        group_results=tuple(
            completed_results[key]
            for key in index.group_keys
            if key in completed_results
        ),
        newly_completed_groups=newly_completed,
        skipped_completed_groups=skipped,
        complete=all_expected_complete and not stopped_early,
        resume_command=None if all_expected_complete else resume_command,
    )


def q8_group_loader(
    store: Q8Store,
    *,
    codec: str | Q8FP2Codec = "high2_centered",
) -> Callable[[GroupKey], ContextManager[ProjectionGroup]]:
    """Bind a read-only Q8 store and codec for ``run_out_of_core_evaluation``."""

    def load(key: GroupKey) -> ContextManager[ProjectionGroup]:
        return open_q8_projection_group(store, key, codec=codec)

    return load

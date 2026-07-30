"""Callback-disabled versus callback-enabled backend comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


def array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _ordered_float_bits(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype == np.float16:
        signed = array.view(np.int16).astype(np.int64)
        sign_mask = 1 << 15
        full_mask = (1 << 16) - 1
    elif array.dtype == np.float32:
        signed = array.view(np.int32).astype(np.int64)
        sign_mask = 1 << 31
        full_mask = (1 << 32) - 1
    elif array.dtype == np.float64:
        # Unsigned arithmetic is inconvenient for absolute differences, so
        # map the ordered key into Python integers.
        raw = array.view(np.uint64).reshape(-1)
        keys = np.empty(raw.size, dtype=object)
        for index, value in enumerate(raw):
            integer = int(value)
            keys[index] = (1 << 63) if array.reshape(-1)[index] == 0 else (
                full_mask_64 - integer
                if integer & (1 << 63)
                else integer + (1 << 63)
            )
        return keys.reshape(array.shape)
    else:
        raise ValueError("ULP comparison supports float16, float32, or float64")
    raw = signed & full_mask
    keys = np.where(
        (raw & sign_mask) != 0,
        full_mask - raw,
        raw + sign_mask,
    )
    return np.where(array == 0, sign_mask, keys)


full_mask_64 = (1 << 64) - 1


def ulp_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.asarray(left)
    b = np.asarray(right)
    if a.dtype != b.dtype:
        raise ValueError("ULP arrays must have the same dtype")
    if a.shape != b.shape:
        raise ValueError("ULP arrays must have the same shape")
    if a.dtype not in (np.float16, np.float32, np.float64):
        raise ValueError("ULP arrays must be floating point")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("ULP arrays must be finite")
    ordered_a = _ordered_float_bits(a)
    ordered_b = _ordered_float_bits(b)
    if ordered_a.dtype == object:
        result = np.fromiter(
            (abs(int(x) - int(y)) for x, y in zip(
                ordered_a.flat, ordered_b.flat, strict=True
            )),
            dtype=np.float64,
            count=a.size,
        )
        return result.reshape(a.shape)
    return np.abs(ordered_a - ordered_b).astype(np.uint64)


@dataclass(frozen=True, slots=True)
class ArrayComparison:
    dtype: str
    values: int
    exact_match_fraction: float
    max_abs_difference: float
    max_relative_difference: float
    ulp_p50: float
    ulp_p90: float
    ulp_p99: float
    max_ulp: int
    disabled_sha256: str
    enabled_sha256: str


def compare_arrays(
    callback_disabled: np.ndarray,
    callback_enabled: np.ndarray,
) -> ArrayComparison:
    disabled = np.asarray(callback_disabled)
    enabled = np.asarray(callback_enabled)
    if disabled.shape != enabled.shape or disabled.dtype != enabled.dtype:
        raise ValueError("backend arrays differ in shape or dtype")
    if disabled.dtype not in (np.float16, np.float32, np.float64):
        raise ValueError("backend arrays must be float16, float32, or float64")
    if not np.all(np.isfinite(disabled)) or not np.all(np.isfinite(enabled)):
        raise ValueError("backend arrays must be finite")
    raw_equal = disabled.view(np.uint8).reshape(disabled.shape + (-1,))
    raw_other = enabled.view(np.uint8).reshape(enabled.shape + (-1,))
    exact = np.all(raw_equal == raw_other, axis=-1)
    difference = np.abs(
        disabled.astype(np.float64) - enabled.astype(np.float64)
    )
    denominator = np.maximum(
        np.abs(disabled.astype(np.float64)),
        np.finfo(np.float64).tiny,
    )
    ulps = ulp_distances(disabled, enabled)
    return ArrayComparison(
        dtype=disabled.dtype.str,
        values=int(disabled.size),
        exact_match_fraction=float(np.mean(exact)) if disabled.size else 1.0,
        max_abs_difference=float(np.max(difference, initial=0.0)),
        max_relative_difference=float(
            np.max(difference / denominator, initial=0.0)
        ),
        ulp_p50=float(np.percentile(ulps, 50)) if ulps.size else 0.0,
        ulp_p90=float(np.percentile(ulps, 90)) if ulps.size else 0.0,
        ulp_p99=float(np.percentile(ulps, 99)) if ulps.size else 0.0,
        max_ulp=int(np.max(ulps, initial=0)),
        disabled_sha256=array_sha256(disabled),
        enabled_sha256=array_sha256(enabled),
    )


@dataclass(frozen=True, slots=True)
class InstrumentationEquivalence:
    committed_token_ids_match: bool
    final_output_checksum_match: bool
    array: ArrayComparison
    queue_stalls: int
    dropped_records: int
    status: str

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["array"] = asdict(self.array)
        return result


def compare_instrumented_runs(
    *,
    callback_disabled_token_ids: Iterable[int],
    callback_enabled_token_ids: Iterable[int],
    callback_disabled_output: np.ndarray,
    callback_enabled_output: np.ndarray,
    callback_disabled_checksum: str,
    callback_enabled_checksum: str,
    queue_stalls: int,
    dropped_records: int,
    require_bit_exact: bool = True,
) -> InstrumentationEquivalence:
    if queue_stalls < 0 or dropped_records < 0:
        raise ValueError("queue counters must be nonnegative")
    tokens_match = tuple(map(int, callback_disabled_token_ids)) == tuple(
        map(int, callback_enabled_token_ids)
    )
    checksum_match = callback_disabled_checksum == callback_enabled_checksum
    comparison = compare_arrays(
        callback_disabled_output, callback_enabled_output
    )
    exact_ok = (
        comparison.exact_match_fraction == 1.0
        if require_bit_exact
        else True
    )
    passed = (
        tokens_match
        and checksum_match
        and exact_ok
        and dropped_records == 0
    )
    return InstrumentationEquivalence(
        committed_token_ids_match=tokens_match,
        final_output_checksum_match=checksum_match,
        array=comparison,
        queue_stalls=queue_stalls,
        dropped_records=dropped_records,
        status="pass" if passed else "fail",
    )


@dataclass(frozen=True, slots=True)
class BackendRunOutput:
    directory: Path
    manifest: Mapping[str, object]
    token_ids: tuple[int, ...]
    logits: np.ndarray
    per_token_sha256: tuple[str, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_backend_run_output(
    directory: str | Path,
    *,
    expected_mode: str,
) -> BackendRunOutput:
    root = Path(directory).resolve()
    manifest_path = root / "manifest.json"
    index_path = root / "final_logits.jsonl"
    binary_path = root / "final_logits.f32"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "llama-ranktrace-raw-v1":
        raise ValueError("backend run has the wrong raw format")
    if manifest.get("mode") != expected_mode or manifest.get("run_status") != "complete":
        raise ValueError("backend run mode/status differs")
    if manifest.get("model_sha256_verified_by_tool") is not True:
        raise ValueError("backend run did not verify the model hash")
    if manifest.get("final_logits_written") is not True:
        raise ValueError("backend run did not retain raw final logits")
    if int(manifest.get("queue", {}).get("dropped_record_count", -1)) != 0:
        raise ValueError("backend run dropped callback records")
    declarations = {
        str(entry.get("path")): entry
        for entry in manifest.get("raw_files", ())
        if isinstance(entry, Mapping)
    }
    for path in (index_path, binary_path):
        entry = declarations.get(path.name)
        if entry is None:
            raise ValueError(f"backend run does not declare {path.name}")
        if int(entry.get("bytes", -1)) != path.stat().st_size:
            raise ValueError(f"backend run byte count differs for {path.name}")
        if str(entry.get("sha256", "")).lower() != _sha256_file(path):
            raise ValueError(f"backend run checksum differs for {path.name}")

    binary_size = binary_path.stat().st_size
    arrays: list[np.ndarray] = []
    token_ids: list[int] = []
    checksums: list[str] = []
    intervals: list[tuple[int, int]] = []
    with binary_path.open("rb") as binary:
        for line_number, line in enumerate(
            index_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("dtype") != "F32":
                raise ValueError("final-logit dtype is not raw F32")
            shape = tuple(map(int, record.get("shape", ())))
            if len(shape) != 1 or shape[0] <= 0:
                raise ValueError("final-logit shape is invalid")
            offset = int(record.get("payload_offset", -1))
            length = int(record.get("payload_length", -1))
            if length != shape[0] * 4 or offset < 0 or offset + length > binary_size:
                raise ValueError(f"final-logit bounds invalid on line {line_number}")
            interval = (offset, offset + length)
            if any(interval[0] < end and start < interval[1] for start, end in intervals):
                raise ValueError("final-logit payloads overlap")
            intervals.append(interval)
            binary.seek(offset)
            payload = binary.read(length)
            checksum = hashlib.sha256(payload).hexdigest()
            if checksum != str(record.get("payload_sha256", "")).lower():
                raise ValueError("final-logit payload checksum differs")
            arrays.append(np.frombuffer(payload, dtype="<f4").copy())
            token_ids.append(int(record["token_id"]))
            checksums.append(checksum)
    if not arrays:
        raise ValueError("backend run contains no final logits")
    if tuple(token_ids) != tuple(map(int, manifest.get("committed_token_ids", ()))):
        raise ValueError("final-logit token IDs differ from the manifest")
    if tuple(checksums) != tuple(
        map(str, manifest.get("final_logits_raw_f32_sha256", ()))
    ):
        raise ValueError("final-logit checksums differ from the manifest")
    logits = np.stack(arrays)
    return BackendRunOutput(
        directory=root,
        manifest=manifest,
        token_ids=tuple(token_ids),
        logits=logits,
        per_token_sha256=tuple(checksums),
    )


def compare_backend_directories(
    callback_disabled: str | Path,
    callback_enabled: str | Path,
) -> tuple[InstrumentationEquivalence, BackendRunOutput, BackendRunOutput]:
    disabled = load_backend_run_output(callback_disabled, expected_mode="disabled")
    enabled = load_backend_run_output(callback_enabled, expected_mode="capture")
    identity_fields = (
        "model_path",
        "observed_model_sha256",
        "llama_cpp_commit",
        "prompt_token_ids",
        "planned_committed_token_ids",
        "sequence_id",
        "prompt_domain",
    )
    for field in identity_fields:
        if disabled.manifest.get(field) != enabled.manifest.get(field):
            raise ValueError(f"backend comparison input differs at {field}")
    enabled_queue = enabled.manifest["queue"]
    comparison = compare_instrumented_runs(
        callback_disabled_token_ids=disabled.token_ids,
        callback_enabled_token_ids=enabled.token_ids,
        callback_disabled_output=disabled.logits,
        callback_enabled_output=enabled.logits,
        callback_disabled_checksum=";".join(disabled.per_token_sha256),
        callback_enabled_checksum=";".join(enabled.per_token_sha256),
        queue_stalls=int(enabled_queue["stall_count"]),
        dropped_records=int(enabled_queue["dropped_record_count"]),
        require_bit_exact=True,
    )
    return comparison, disabled, enabled


def write_instrumentation_equivalence(
    callback_disabled: str | Path,
    callback_enabled: str | Path,
    output_directory: str | Path,
) -> tuple[Path, Path, Path]:
    comparison, disabled, enabled = compare_backend_directories(
        callback_disabled, callback_enabled
    )
    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    calibration_path = output / "backend_calibration.csv"
    equivalence_path = output / "instrumentation_equivalence.csv"
    markdown_path = output / "INSTRUMENTATION_EQUIVALENCE.md"
    row = {
        "status": comparison.status,
        "model_sha256": enabled.manifest["observed_model_sha256"],
        "llama_cpp_commit": enabled.manifest["llama_cpp_commit"],
        "sequence_id": enabled.manifest["sequence_id"],
        "committed_tokens": len(enabled.token_ids),
        "committed_token_ids_match": comparison.committed_token_ids_match,
        "final_output_checksum_match": comparison.final_output_checksum_match,
        "dtype": comparison.array.dtype,
        "values": comparison.array.values,
        "exact_match_fraction": comparison.array.exact_match_fraction,
        "max_abs_difference": comparison.array.max_abs_difference,
        "max_relative_difference": comparison.array.max_relative_difference,
        "ulp_p50": comparison.array.ulp_p50,
        "ulp_p90": comparison.array.ulp_p90,
        "ulp_p99": comparison.array.ulp_p99,
        "maximum_ulp": comparison.array.max_ulp,
        "queue_stalls": comparison.queue_stalls,
        "dropped_records": comparison.dropped_records,
        "observed_backend_difference": comparison.array.max_abs_difference,
        "conservative_empirical_envelope": comparison.array.max_abs_difference,
        "proven_analytical_envelope": "not_established_by_empirical_comparison",
        "used_for_timing": False,
    }
    for path in (calibration_path, equivalence_path):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(row))
            writer.writeheader()
            writer.writerow(row)
    markdown_path.write_text(
        "\n".join(
            (
                "# Instrumentation Equivalence",
                "",
                f"Status: **{comparison.status.upper()}**",
                "",
                f"- Disabled run: `{disabled.directory}`",
                f"- Enabled run: `{enabled.directory}`",
                f"- Committed token IDs match: {comparison.committed_token_ids_match}",
                f"- Final checksum match: {comparison.final_output_checksum_match}",
                f"- Exact F32 logit match fraction: {comparison.array.exact_match_fraction:.9f}",
                f"- Maximum absolute difference: {comparison.array.max_abs_difference:.9g}",
                f"- ULP p50 / p90 / p99 / max: {comparison.array.ulp_p50:g} / "
                f"{comparison.array.ulp_p90:g} / {comparison.array.ulp_p99:g} / "
                f"{comparison.array.max_ulp}",
                f"- Queue stalls: {comparison.queue_stalls}",
                f"- Dropped records: {comparison.dropped_records}",
                "",
                "The observed maximum is an empirical result for this fixed run, "
                "not a universal proven backend-error bound.",
                "",
            )
        ),
        encoding="utf-8",
    )
    return calibration_path, equivalence_path, markdown_path

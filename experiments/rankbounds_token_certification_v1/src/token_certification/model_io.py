"""Read-only mmap access to the authoritative final head and Q8 experts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from rankbounds_nvme.bounds import (
    _underflow_allowance,
    gamma as fp_gamma,
    nonnegative_matvec_upper,
    nonnegative_product_upper,
    nonnegative_sum_upper,
)
from rankbounds_nvme.gguf import GGMLType, GGUFFile, GGUFTensor, read_gguf
from rankbounds_nvme.q8_store import Q8_0_DTYPE, Q8Store

from .intervals import RowMatrix


AUTHORITATIVE_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)


def require_verified_model(
    model_path: str | Path, verification_json: str | Path
) -> dict[str, Any]:
    """Require the separately completed full-file hash verification."""

    model = Path(model_path).resolve()
    report_path = Path(verification_json).resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    model_report = report.get("model", {})
    if report.get("status") != "verified":
        raise ValueError("authoritative model verification status is not verified")
    if model_report.get("sha256_verified") is not True:
        raise ValueError("authoritative model SHA verification did not pass")
    if str(model_report.get("observed_sha256", "")).lower() != AUTHORITATIVE_SHA256:
        raise ValueError("authoritative model SHA differs from the experiment contract")
    if Path(str(model_report.get("absolute_path", ""))).resolve() != model:
        raise ValueError("verified model path differs from requested model path")
    stat = model.stat()
    if int(model_report.get("file_size_bytes", -1)) != stat.st_size:
        raise ValueError("model size changed after verification")
    reported_mtime = model_report.get("last_write_time_utc")
    if not isinstance(reported_mtime, str) or not reported_mtime.strip():
        raise ValueError("model verification omits last-write time")
    try:
        verified_timestamp = datetime.fromisoformat(
            reported_mtime.replace("Z", "+00:00")
        )
    except ValueError as exc:
        raise ValueError("model verification last-write time is invalid") from exc
    if verified_timestamp.tzinfo is None:
        raise ValueError("model verification last-write time lacks timezone")
    observed_timestamp = datetime.fromtimestamp(
        stat.st_mtime, timezone.utc
    )
    # The verifier serializes microseconds while NTFS stores 100 ns ticks.
    if abs(
        observed_timestamp.timestamp()
        - verified_timestamp.astimezone(timezone.utc).timestamp()
    ) > 1e-6:
        raise ValueError("model last-write time changed after verification")
    return report


class Q8MatrixRows(RowMatrix):
    """Logical ``[row,input]`` reader for a two-dimensional GGUF Q8_0 tensor."""

    def __init__(self, gguf: GGUFFile, tensor: GGUFTensor):
        if tensor.ggml_type != int(GGMLType.Q8_0):
            raise ValueError(f"{tensor.name} is not Q8_0")
        if len(tensor.dimensions) != 2:
            raise ValueError(f"{tensor.name} is not a matrix")
        input_size, row_count = map(int, tensor.dimensions)
        if input_size % 32:
            raise ValueError(f"{tensor.name} input width is not Q8 block aligned")
        self.gguf = gguf
        self.tensor = tensor
        self._shape = (row_count, input_size)
        self._blocks = np.memmap(
            gguf.path,
            dtype=Q8_0_DTYPE,
            mode="r",
            offset=tensor.absolute_offset,
            shape=(row_count, input_size // 32),
            order="C",
        )

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    def rows(self, start: int, stop: int) -> np.ndarray:
        if not 0 <= start <= stop <= self._shape[0]:
            raise IndexError("Q8 matrix row range is invalid")
        blocks = self._blocks[start:stop]
        scales = blocks["scale_bits"].view("<f2").astype(np.float64)
        codes = blocks["codes"].astype(np.float64)
        return (codes * scales[..., np.newaxis]).reshape(
            stop - start, self._shape[1]
        )

    def matvec(self, vector: np.ndarray, *, chunk_rows: int = 4096) -> np.ndarray:
        x = np.asarray(vector, dtype=np.float64)
        if x.shape != (self._shape[1],):
            raise ValueError("Q8 matrix/vector dimensions differ")
        x_blocks = x.reshape(-1, 32)
        result = np.empty(self._shape[0], dtype=np.float64)
        for start in range(0, self._shape[0], chunk_rows):
            stop = min(start + chunk_rows, self._shape[0])
            blocks = self._blocks[start:stop]
            scales = blocks["scale_bits"].view("<f2").astype(np.float64)
            codes = blocks["codes"].astype(np.float64)
            integer_dot = np.einsum(
                "rbi,bi->rb", codes, x_blocks, optimize=True
            )
            result[start:stop] = np.sum(
                integer_dot * scales, axis=1, dtype=np.float64
            )
        return result

    def row_norms(self, *, chunk_rows: int = 4096) -> np.ndarray:
        """Outward row norms without materialising dequantized rows."""

        result = np.empty(self._shape[0], dtype=np.float64)
        blocks_per_row = self._shape[1] // 32
        factor = float(
            nonnegative_sum_upper(1.0, fp_gamma(2 * blocks_per_row + 1))
        )
        for start in range(0, self._shape[0], chunk_rows):
            stop = min(start + chunk_rows, self._shape[0])
            blocks = self._blocks[start:stop]
            scales = blocks["scale_bits"].view("<f2").astype(np.float64)
            codes = blocks["codes"].astype(np.int64)
            code_square_sum = np.sum(codes * codes, axis=2, dtype=np.int64)
            terms = scales * scales * code_square_sum.astype(np.float64)
            nominal = np.sum(terms, axis=1, dtype=np.float64)
            square_upper = nonnegative_product_upper(
                np.maximum(nominal, 0.0), factor
            )
            norms = np.nextafter(np.sqrt(square_upper), np.inf)
            result[start:stop] = np.where(
                np.all(code_square_sum == 0, axis=1), 0.0, norms
            )
        return result

    def matvec_rounding_error(
        self, vector: np.ndarray, *, chunk_rows: int = 4096
    ) -> np.ndarray:
        """Float64 centre-computation error for :meth:`matvec`."""

        x = np.asarray(vector, dtype=np.float64)
        if x.shape != (self._shape[1],):
            raise ValueError("Q8 matrix/vector dimensions differ")
        absolute_x = np.abs(x)
        result = np.empty(self._shape[0], dtype=np.float64)
        operations = (
            2 * self._shape[1]
            + 2 * (self._shape[1] // 32)
            + 4
        )
        factor = fp_gamma(operations)
        for start in range(0, self._shape[0], chunk_rows):
            stop = min(start + chunk_rows, self._shape[0])
            absolute_rows = np.abs(self.rows(start, stop))
            # The nonnegative reduction is itself rounded upward before it
            # is multiplied by gamma.  Using the raw computed reduction here
            # would be circular and could underestimate the error bound.
            absolute_dot_upper = nonnegative_matvec_upper(
                absolute_rows, absolute_x
            )
            bound = nonnegative_sum_upper(
                nonnegative_product_upper(
                    absolute_dot_upper, factor
                ),
                _underflow_allowance(operations),
            )
            exact_zero = np.all(
                (absolute_rows == 0.0)
                | (absolute_x[np.newaxis, :] == 0.0),
                axis=1,
            )
            result[start:stop] = np.where(exact_zero, 0.0, bound)
        return result

    def close(self) -> None:
        mapped = getattr(self._blocks, "_mmap", None)
        if mapped is not None:
            mapped.close()


class F32MatrixRows(RowMatrix):
    def __init__(self, gguf: GGUFFile, tensor: GGUFTensor):
        if tensor.ggml_type != int(GGMLType.F32) or len(tensor.dimensions) != 2:
            raise ValueError(f"{tensor.name} is not a two-dimensional F32 tensor")
        input_size, row_count = map(int, tensor.dimensions)
        self._shape = (row_count, input_size)
        self._values = np.memmap(
            gguf.path,
            dtype="<f4",
            mode="r",
            offset=tensor.absolute_offset,
            shape=self._shape,
            order="C",
        )

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    def rows(self, start: int, stop: int) -> np.ndarray:
        if not 0 <= start <= stop <= self._shape[0]:
            raise IndexError("F32 matrix row range is invalid")
        return np.asarray(self._values[start:stop], dtype=np.float64)

    def close(self) -> None:
        mapped = getattr(self._values, "_mmap", None)
        if mapped is not None:
            mapped.close()


@dataclass
class ModelFinalHead:
    gguf: GGUFFile
    experts: Q8Store
    output_norm: np.ndarray
    unembedding: RowMatrix
    epsilon: float

    @classmethod
    def open(cls, model_path: str | Path) -> "ModelFinalHead":
        gguf = read_gguf(model_path)
        norm_tensor = gguf.tensor("output_norm.weight")
        if (
            norm_tensor.ggml_type != int(GGMLType.F32)
            or norm_tensor.dimensions != (2048,)
        ):
            raise ValueError("output_norm.weight is not the expected F32[2048]")
        norm_map = np.memmap(
            gguf.path,
            dtype="<f4",
            mode="r",
            offset=norm_tensor.absolute_offset,
            shape=(2048,),
            order="C",
        )
        norm = np.array(norm_map, dtype=np.float64, copy=True)
        mapped = getattr(norm_map, "_mmap", None)
        if mapped is not None:
            mapped.close()

        output = gguf.tensor("output.weight")
        if output.dimensions != (2048, 248320):
            raise ValueError(
                f"output.weight dimensions {output.dimensions} differ from "
                "(2048, 248320)"
            )
        if output.ggml_type == int(GGMLType.Q8_0):
            rows: RowMatrix = Q8MatrixRows(gguf, output)
        elif output.ggml_type == int(GGMLType.F32):
            rows = F32MatrixRows(gguf, output)
        else:
            raise ValueError(f"unsupported output.weight type {output.type_name}")
        epsilon_key = "qwen35moe.attention.layer_norm_rms_epsilon"
        epsilon = float(gguf.metadata.get(epsilon_key, 0.0))
        if epsilon <= 0:
            raise ValueError(f"missing/invalid model RMS epsilon {epsilon_key}")
        return cls(
            gguf=gguf,
            experts=Q8Store(gguf),
            output_norm=norm,
            unembedding=rows,
            epsilon=epsilon,
        )

    def close(self) -> None:
        close = getattr(self.unembedding, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> "ModelFinalHead":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

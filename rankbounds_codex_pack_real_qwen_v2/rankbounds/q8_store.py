"""Read-only, source-preserving access to GGUF Q8_0 expert tensors."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol
import hashlib
import os

import numpy as np

from .codecs import Q8FP2Codec, ScaledSplit, apply_scales, get_codec
from .gguf import (
    GGMLType,
    GGUFFile,
    GGUFFormatError,
    GGUFTensor,
    Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_WEIGHTS,
    RoutedExpertTensor,
    discover_routed_expert_tensors,
    read_gguf,
)


Q8_0_DTYPE = np.dtype(
    [
        ("scale_bits", "<u2"),
        ("codes", "i1", (Q8_0_BLOCK_WEIGHTS,)),
    ],
    align=False,
)
if Q8_0_DTYPE.itemsize != Q8_0_BLOCK_BYTES:  # pragma: no cover - invariant
    raise RuntimeError(
        f"Q8_0 dtype is {Q8_0_DTYPE.itemsize} bytes, expected "
        f"{Q8_0_BLOCK_BYTES}"
    )


class Q8ExpertWeightStore(Protocol):
    """Scientific adapter contract from the project specification."""

    def tensor_metadata(
        self, layer: int, expert: int, projection: str
    ) -> dict[str, Any]: ...

    def raw_codes_and_scales(
        self, layer: int, expert: int, projection: str
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def dequantized_matrix(
        self,
        layer: int,
        expert: int,
        projection: str,
        dtype: Any = np.float64,
    ) -> np.ndarray: ...

    def base_and_residual(
        self,
        layer: int,
        expert: int,
        projection: str,
        codec: str | Q8FP2Codec,
    ) -> tuple[np.ndarray, np.ndarray]: ...


class Q8ExpertSlice:
    """A lazily mapped, read-only expert matrix.

    Rows are logical output coordinates; within each row the input dimension
    is represented by contiguous Q8_0 blocks. ``scale_bits`` and ``codes``
    remain direct views of the source bytes.
    """

    def __init__(
        self,
        path: Path,
        tensor: GGUFTensor,
        expert_id: int,
    ) -> None:
        if tensor.ggml_type != int(GGMLType.Q8_0):
            raise GGUFFormatError(
                f"tensor {tensor.name!r} is {tensor.type_name}, not Q8_0"
            )
        if len(tensor.dimensions) != 3:
            raise GGUFFormatError(
                f"expert tensor {tensor.name!r} must have three dimensions"
            )
        input_size, output_size, expert_count = tensor.dimensions
        if input_size % Q8_0_BLOCK_WEIGHTS:
            raise GGUFFormatError(
                f"tensor {tensor.name!r} input dimension {input_size} is not "
                f"divisible by {Q8_0_BLOCK_WEIGHTS}"
            )
        if not 0 <= expert_id < expert_count:
            raise IndexError(
                f"expert {expert_id} outside [0, {expert_count}) for "
                f"{tensor.name}"
            )

        self.path = path
        self.tensor = tensor
        self.expert_id = expert_id
        self.input_size = input_size
        self.output_size = output_size
        self.expert_count = expert_count
        self.blocks_per_row = input_size // Q8_0_BLOCK_WEIGHTS
        self.row_nbytes = self.blocks_per_row * Q8_0_BLOCK_BYTES
        self.expert_nbytes = self.output_size * self.row_nbytes
        self.absolute_offset = (
            tensor.absolute_offset + expert_id * self.expert_nbytes
        )

        file_size = path.stat().st_size
        if self.absolute_offset + self.expert_nbytes > file_size:
            raise GGUFFormatError(
                f"expert slice {tensor.name}[{expert_id}] exceeds EOF"
            )
        self._blocks = np.memmap(
            path,
            dtype=Q8_0_DTYPE,
            mode="r",
            offset=self.absolute_offset,
            shape=(self.output_size, self.blocks_per_row),
            order="C",
        )

    @property
    def raw_blocks(self) -> np.ndarray:
        """Structured ``(output, input/32)`` source block view."""

        return self._blocks

    @property
    def scale_bits(self) -> np.ndarray:
        """Little-endian uint16 fp16 bit patterns, without conversion."""

        return self._blocks["scale_bits"]

    @property
    def codes(self) -> np.ndarray:
        """Signed int8 source codes with shape ``(output, blocks, 32)``."""

        return self._blocks["codes"]

    def scales(self, *, dtype: Any | None = None) -> np.ndarray:
        """Interpret source scale bits as binary16, optionally widening."""

        values = self.scale_bits.view(np.dtype("<f2"))
        if dtype is None:
            return values
        target = np.dtype(dtype)
        if target.kind != "f":
            raise TypeError("scale dtype must be floating point")
        return values.astype(target, copy=False)

    def raw_row(self, row: int) -> np.ndarray:
        if not 0 <= row < self.output_size:
            raise IndexError(f"row {row} outside [0, {self.output_size})")
        return self._blocks[row]

    def dequantize_rows(
        self,
        start: int = 0,
        stop: int | None = None,
        *,
        dtype: Any = np.float32,
    ) -> np.ndarray:
        """Dequantize a contiguous output-row range.

        This is an explicit computational view only. Source scale bits and
        codes remain available through :attr:`scale_bits` and :attr:`codes`.
        """

        end = self.output_size if stop is None else stop
        if not 0 <= start <= end <= self.output_size:
            raise IndexError(
                f"invalid row range [{start}, {end}) for {self.output_size} rows"
            )
        target = np.dtype(dtype)
        if target.kind != "f":
            raise TypeError("dequantization dtype must be floating point")
        blocks = self._blocks[start:end]
        scales = blocks["scale_bits"].view(np.dtype("<f2")).astype(
            target, copy=False
        )
        codes = blocks["codes"].astype(target, copy=False)
        values = codes * scales[..., np.newaxis]
        return values.reshape(end - start, self.input_size)

    def dequantize(self, *, dtype: Any = np.float32) -> np.ndarray:
        return self.dequantize_rows(dtype=dtype)

    def dequantize_row(
        self, row: int, *, dtype: Any = np.float32
    ) -> np.ndarray:
        if not 0 <= row < self.output_size:
            raise IndexError(f"row {row} outside [0, {self.output_size})")
        return self.dequantize_rows(row, row + 1, dtype=dtype)[0]

    def close(self) -> None:
        """Release this slice's memory map when no derived views remain."""

        mmap_object = getattr(self._blocks, "_mmap", None)
        if mmap_object is not None:
            mmap_object.close()

    def __enter__(self) -> "Q8ExpertSlice":
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()


class Q8Store:
    """Resolve and map Q8_0 tensors from one parsed GGUF file."""

    def __init__(
        self,
        source: GGUFFile | str | os.PathLike[str],
    ) -> None:
        self.gguf = source if isinstance(source, GGUFFile) else read_gguf(source)
        self.path = self.gguf.path

    def tensor(self, tensor: GGUFTensor | RoutedExpertTensor | str) -> GGUFTensor:
        if isinstance(tensor, RoutedExpertTensor):
            return tensor.tensor
        if isinstance(tensor, GGUFTensor):
            return tensor
        if isinstance(tensor, str):
            return self.gguf.tensor(tensor)
        raise TypeError(f"unsupported tensor reference {type(tensor)!r}")

    def tensor_blocks(
        self, tensor: GGUFTensor | RoutedExpertTensor | str
    ) -> np.memmap:
        """Map an entire 3-D Q8_0 expert tensor without loading it."""

        descriptor = self.tensor(tensor)
        if descriptor.ggml_type != int(GGMLType.Q8_0):
            raise GGUFFormatError(
                f"tensor {descriptor.name!r} is not Q8_0"
            )
        if len(descriptor.dimensions) != 3:
            raise GGUFFormatError(
                f"tensor {descriptor.name!r} is not three-dimensional"
            )
        input_size, output_size, expert_count = descriptor.dimensions
        if input_size % Q8_0_BLOCK_WEIGHTS:
            raise GGUFFormatError(
                f"tensor {descriptor.name!r} has a non-block-aligned input"
            )
        return np.memmap(
            self.path,
            dtype=Q8_0_DTYPE,
            mode="r",
            offset=descriptor.absolute_offset,
            shape=(
                expert_count,
                output_size,
                input_size // Q8_0_BLOCK_WEIGHTS,
            ),
            order="C",
        )

    def expert(
        self,
        tensor: GGUFTensor | RoutedExpertTensor | str,
        expert_id: int,
    ) -> Q8ExpertSlice:
        return Q8ExpertSlice(self.path, self.tensor(tensor), expert_id)

    def routed_tensors(self, **kwargs: Any) -> tuple[RoutedExpertTensor, ...]:
        return discover_routed_expert_tensors(self.gguf, **kwargs)

    def routed_tensor(self, layer: int, projection: str) -> RoutedExpertTensor:
        if projection not in ("gate", "up", "down"):
            raise ValueError("projection must be 'gate', 'up', or 'down'")
        for item in self.routed_tensors():
            if item.layer == layer and item.projection == projection:
                return item
        raise KeyError(f"blk.{layer}.ffn_{projection}_exps.weight")

    def tensor_metadata(
        self, layer: int, expert: int, projection: str
    ) -> dict[str, Any]:
        routed = self.routed_tensor(layer, projection)
        if not 0 <= expert < routed.expert_count:
            raise IndexError(
                f"expert {expert} outside [0, {routed.expert_count})"
            )
        return {
            "layer": layer,
            "expert": expert,
            "projection": projection,
            "tensor_name": routed.tensor.name,
            "dimensions": routed.tensor.dimensions,
            "logical_shape": (routed.output_size, routed.input_size),
            "quant_type": routed.tensor.type_name,
            "block_size": Q8_0_BLOCK_WEIGHTS,
            "block_bytes": Q8_0_BLOCK_BYTES,
            "scale_dtype": "binary16_le",
            "encoded_bytes": routed.expert_nbytes,
            "file_offset": routed.expert_absolute_offset(expert),
            "layout": "expert,output,input; GGML ne0/input contiguous",
            "transposed": False,
        }

    def raw_codes_and_scales(
        self,
        layer: int,
        expert: int,
        projection: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Copy original scale bit patterns and signed codes."""

        with self.expert(self.routed_tensor(layer, projection), expert) as view:
            return np.array(view.scale_bits, copy=True), np.array(
                view.codes, copy=True
            )

    def dequantized_matrix(
        self,
        layer: int,
        expert: int,
        projection: str,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        with self.expert(self.routed_tensor(layer, projection), expert) as view:
            return np.array(view.dequantize(dtype=dtype), copy=True)

    def base_and_residual(
        self,
        layer: int,
        expert: int,
        projection: str,
        codec: str | Q8FP2Codec,
    ) -> tuple[np.ndarray, np.ndarray]:
        selected = get_codec(codec) if isinstance(codec, str) else codec
        with self.expert(self.routed_tensor(layer, projection), expert) as view:
            codes = np.asarray(view.codes)
            split = selected.split_codes(codes)
            scaled: ScaledSplit = apply_scales(
                split, view.scales(dtype=np.float64), codes
            )
            shape = (view.output_size, view.input_size)
            return scaled.base.reshape(shape), scaled.residual.reshape(shape)

    def expert_sha256(
        self,
        layer: int,
        expert: int,
        projection: str,
        *,
        chunk_size: int = 8 * 1024 * 1024,
    ) -> str:
        routed = self.routed_tensor(layer, projection)
        offset = routed.expert_absolute_offset(expert)
        remaining = routed.expert_nbytes
        digest = hashlib.sha256()
        with self.path.open("rb", buffering=0) as stream:
            stream.seek(offset)
            while remaining:
                chunk = stream.read(min(chunk_size, remaining))
                if not chunk:
                    raise EOFError("unexpected EOF while hashing expert slice")
                digest.update(chunk)
                remaining -= len(chunk)
        return digest.hexdigest()

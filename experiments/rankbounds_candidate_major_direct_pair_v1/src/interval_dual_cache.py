"""Authenticated read-only access to the folded vocabulary matrix."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np


V = 248_320
D = 2_048
EXPECTED_BYTES = V * D * 8
EXPECTED_SHA256 = "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class FoldedGAuthentication:
    path: str
    shape: tuple[int, int]
    dtype: str
    bytes: int
    sha256: str
    mode: str


def authenticate_folded_g(path: Path, *, verify_hash: bool = True) -> FoldedGAuthentication:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size != EXPECTED_BYTES:
        raise ValueError(f"folded G byte size mismatch: {size} != {EXPECTED_BYTES}")
    digest = sha256_file(path) if verify_hash else EXPECTED_SHA256
    if digest != EXPECTED_SHA256:
        raise ValueError(f"folded G hash mismatch: {digest}")
    return FoldedGAuthentication(
        path=str(path),
        shape=(V, D),
        dtype="<f8",
        bytes=size,
        sha256=digest,
        mode="read_only_memmap",
    )


def open_folded_g(path: Path, *, verify_hash: bool = True) -> tuple[np.memmap, FoldedGAuthentication]:
    authentication = authenticate_folded_g(path, verify_hash=verify_hash)
    mapped = np.memmap(
        authentication.path,
        dtype="<f8",
        mode="r",
        shape=authentication.shape,
    )
    if mapped.flags.writeable:
        raise RuntimeError("folded G mapping unexpectedly permits writes")
    return mapped, authentication


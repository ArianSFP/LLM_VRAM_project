from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


WORK_DIR = Path(__file__).resolve().parents[1]
PACKAGE_DIR = WORK_DIR / "artifacts" / "gpu_pilot"


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def test_compact_gpu_package_authenticates_and_has_expected_geometry() -> None:
    npz = PACKAGE_DIR / "l38_l39_selected_q8.npz"
    manifest = json.loads(
        (PACKAGE_DIR / "l38_l39_selected_q8.manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "authenticated_static_pack"
    assert manifest["trace_authentication_status"] == "pass"
    assert manifest["cpu_expert_matrix_arithmetic"] is False
    assert _file_sha(npz) == manifest["npz_sha256"]
    with np.load(npz, allow_pickle=False) as archive:
        assert archive["codes"].shape == (2, 8, 2048, 16, 32)
        assert archive["scale_bits"].shape == (2, 8, 2048, 16)
        assert archive["activations"].shape == (2, 8, 512)
        assert archive["layers"].tolist() == [38, 39]
        for name in archive.files:
            assert _array_sha(archive[name]) == manifest["array_sha256"][name]

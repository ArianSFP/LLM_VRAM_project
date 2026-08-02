from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from token_certification.model_io import (
    AUTHORITATIVE_SHA256,
    require_verified_model,
)


def _report(model: Path) -> dict[str, object]:
    stat = model.stat()
    return {
        "status": "verified",
        "model": {
            "sha256_verified": True,
            "observed_sha256": AUTHORITATIVE_SHA256,
            "absolute_path": str(model.resolve()),
            "file_size_bytes": stat.st_size,
            "last_write_time_utc": datetime.fromtimestamp(
                stat.st_mtime, timezone.utc
            ).isoformat(),
        },
    }


def test_verified_model_guard_rejects_same_size_mtime_change(
    tmp_path: Path,
) -> None:
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"same-size fixture")
    report_path = tmp_path / "verification.json"
    report_path.write_text(json.dumps(_report(model)), encoding="utf-8")
    require_verified_model(model, report_path)

    current = model.stat().st_mtime
    model.touch()
    # Some file systems can coalesce a touch; force a visible one-second
    # change while preserving file size.
    import os

    os.utime(model, (current + 1.0, current + 1.0))
    with pytest.raises(ValueError, match="last-write time changed"):
        require_verified_model(model, report_path)

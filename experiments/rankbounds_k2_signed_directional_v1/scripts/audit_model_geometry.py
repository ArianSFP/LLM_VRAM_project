"""Emit a metadata-only, read-only authoritative GGUF geometry audit."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR))

from src.gguf_tensor_reader import (  # noqa: E402
    read_gguf_index,
    validate_qwen35moe_geometry,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    index = read_gguf_index(args.model)
    geometry = validate_qwen35moe_geometry(index)
    print(
        json.dumps(
            {
                "schema": "rankbounds-k2-model-geometry-audit-v1",
                "status": "pass",
                "gguf_version": index.version,
                "metadata_entries": len(index.metadata),
                "tensor_count": len(index.tensors),
                "file_size": index.file_size,
                "access_mode": index.access_mode,
                "geometry": asdict(geometry),
                "payload_dequantized": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

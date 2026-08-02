#!/usr/bin/env python3
"""Independently authenticate one genuine raw K=2 trace capture.

The manifest hash is an external input on purpose: a digest stored inside the
capture directory cannot authenticate that directory.  The emitted summary
contains identities and counts only; scientific tensor values stay remote.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from raw_capture_assembler import (  # noqa: E402
    CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES,
    EXPECTED_LLAMA_CPP_COMMIT,
    EXPECTED_MODEL_SHA256,
    REPLAY_INPUT_BYTES_PER_TOKEN,
    assemble_raw_capture,
)


def _sha256(value: str) -> str:
    normalized = value.strip().lower()
    if len(normalized) != 64 or any(ch not in "0123456789abcdef" for ch in normalized):
        raise argparse.ArgumentTypeError("expected a 64-character SHA-256 digest")
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", type=_sha256, required=True)
    parser.add_argument("--expected-capture-map-sha256", type=_sha256, required=True)
    parser.add_argument("--expected-graph-sha256", type=_sha256, required=True)
    parser.add_argument("--expected-model-sha256", type=_sha256, default=EXPECTED_MODEL_SHA256)
    parser.add_argument("--expected-llama-cpp-commit", default=EXPECTED_LLAMA_CPP_COMMIT)
    parser.add_argument("--expected-tensor-count", type=int, required=True)
    parser.add_argument("--expected-token-count", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.expected_tensor_count <= 0 or args.expected_token_count <= 0:
        raise ValueError("expected counts must be strictly positive")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {args.output}")

    assembled = assemble_raw_capture(
        args.capture,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_model_sha256=args.expected_model_sha256,
        expected_llama_cpp_commit=args.expected_llama_cpp_commit,
        expected_capture_map_sha256=args.expected_capture_map_sha256,
        expected_graph_sha256=args.expected_graph_sha256,
    )

    if assembled.replay_readiness != "ready":
        raise RuntimeError(f"replay inputs are not ready: {assembled.replay_block_reason}")
    if assembled.missing_replay_inputs:
        raise RuntimeError(f"assembler reported missing replay inputs: {assembled.missing_replay_inputs}")
    if len(assembled.tensors) != args.expected_tensor_count:
        raise RuntimeError(
            f"authenticated tensor count differs: {len(assembled.tensors)} != {args.expected_tensor_count}"
        )
    if len(assembled.token_positions) != args.expected_token_count:
        raise RuntimeError(
            f"authenticated token count differs: {len(assembled.token_positions)} != {args.expected_token_count}"
        )

    expected_roles = tuple(CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES)
    expected_replay_count = args.expected_token_count * len(expected_roles)
    if len(assembled.replay_inputs) != expected_replay_count:
        raise RuntimeError(
            f"authenticated replay-input count differs: {len(assembled.replay_inputs)} != {expected_replay_count}"
        )
    for token_position in assembled.token_positions:
        observed_roles = tuple(
            item.semantic_role
            for item in assembled.replay_inputs
            if item.token_position == token_position
        )
        if observed_roles != expected_roles:
            raise RuntimeError(
                f"replay-input roles/order differ at token {token_position}: {observed_roles}"
            )

    # Force every descriptor through its re-authenticating, stride-aware loader.
    # No scientific payload values are serialized into the summary.
    for tensor in assembled.tensors:
        tensor.load()
    for replay_input in assembled.replay_inputs:
        replay_input.load()

    replay_payload_bytes = sum(item.payload_length for item in assembled.replay_inputs)
    expected_replay_bytes = args.expected_token_count * REPLAY_INPUT_BYTES_PER_TOKEN
    if replay_payload_bytes != expected_replay_bytes:
        raise RuntimeError(
            f"replay-input payload bytes differ: {replay_payload_bytes} != {expected_replay_bytes}"
        )

    selection = assembled.manifest["capture_selection"]
    summary = {
        "schema": "rankbounds-genuine-raw-capture-audit-v1",
        "status": "pass",
        "scientific_use_authorized_for_replay": True,
        "capture_directory": str(args.capture.resolve()),
        "manifest_sha256": assembled.manifest_sha256,
        "model_sha256": args.expected_model_sha256,
        "llama_cpp_commit": args.expected_llama_cpp_commit,
        "graph_sha256": selection["graph_sha256"],
        "capture_map_sha256": selection["capture_map_sha256"],
        "replay_readiness": assembled.replay_readiness,
        "replay_block_reason": assembled.replay_block_reason,
        "missing_replay_inputs": list(assembled.missing_replay_inputs),
        "token_positions": list(assembled.token_positions),
        "authenticated_tensor_count": len(assembled.tensors),
        "loaded_tensor_count": len(assembled.tensors),
        "authenticated_tensor_payload_bytes": sum(
            tensor.metadata.payload_length for tensor in assembled.tensors
        ),
        "authenticated_replay_input_count": len(assembled.replay_inputs),
        "loaded_replay_input_count": len(assembled.replay_inputs),
        "replay_input_roles": list(expected_roles),
        "authenticated_replay_input_payload_bytes": replay_payload_bytes,
        "raw_file_sha256": dict(sorted(assembled.raw_file_sha256.items())),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

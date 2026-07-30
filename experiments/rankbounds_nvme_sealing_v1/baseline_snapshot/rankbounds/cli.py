"""Command-line interface for model inspection, validation, and trace checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import unittest

from .gguf import read_gguf
from .provenance import load_model_config, resolve_model_path
from .traces import QWEN36_35B_A3B_GEOMETRY, TraceDataset
from .workflow import run_real_weight_stage


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _integers(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not parsed:
        raise argparse.ArgumentTypeError("list cannot be empty")
    return parsed


def _strings(value: str) -> tuple[str, ...]:
    parsed = tuple(part.strip() for part in value.split(",") if part.strip())
    if not parsed:
        raise argparse.ArgumentTypeError("list cannot be empty")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rankbounds")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser("inspect-model")
    inspect.add_argument("--model")

    run = subparsers.add_parser("run-weight-stage")
    run.add_argument("--model")
    run.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "runs" / "real_qwen_weight_pilot"),
    )
    run.add_argument("--layers", type=_integers, default=(0, 13, 26, 39))
    run.add_argument(
        "--experts",
        type=_integers,
        default=(0, 1, 31, 63, 127, 191, 254, 255),
    )
    run.add_argument(
        "--codecs",
        type=_strings,
        default=(
            "high2_trunc",
            "high2_centered",
            "four_level_exact_residual",
        ),
    )
    run.add_argument(
        "--skip-hash-verification",
        action="store_true",
        help="Only for repeated local development; provenance remains marked.",
    )

    trace = subparsers.add_parser("trace-check")
    trace.add_argument("--manifest", required=True)
    trace.add_argument("--model-sha256")

    subparsers.add_parser("self-test")
    return parser


def command_inspect(model: str | None) -> int:
    path = resolve_model_path(PROJECT_ROOT, model)
    gguf = read_gguf(path)
    routed = gguf.discover_routed_expert_tensors()
    quantization: dict[str, int] = {}
    for tensor in gguf.tensors:
        quantization[tensor.type_name] = quantization.get(tensor.type_name, 0) + 1
    payload = {
        "path": str(path),
        "bytes": gguf.file_size,
        "version": gguf.version,
        "architecture": gguf.metadata.get("general.architecture"),
        "name": gguf.metadata.get("general.name"),
        "tensor_count": gguf.tensor_count,
        "metadata_count": gguf.metadata_count,
        "quantization_tensor_counts": quantization,
        "routed_tensors": len(routed),
        "layers": len({item.layer for item in routed}),
        "experts": routed[0].expert_count,
        "gate_up_shape": [
            routed[0].output_size,
            routed[0].input_size,
        ],
        "down_shape": [
            next(item for item in routed if item.projection == "down").output_size,
            next(item for item in routed if item.projection == "down").input_size,
        ],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def command_self_test() -> int:
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "inspect-model":
        return command_inspect(arguments.model)
    if arguments.command == "self-test":
        return command_self_test()
    if arguments.command == "trace-check":
        configured_hash = str(
            load_model_config(PROJECT_ROOT)["model_sha256"]
        )
        dataset = TraceDataset.open(
            arguments.manifest,
            expected_model_sha256=(
                arguments.model_sha256 or configured_hash
            ),
            expected_geometry=QWEN36_35B_A3B_GEOMETRY,
        )
        print(
            json.dumps(
                dataset.validate().__dict__,
                indent=2,
                sort_keys=True,
                default=list,
            )
        )
        return 0
    if arguments.command == "run-weight-stage":
        summary = run_real_weight_stage(
            PROJECT_ROOT,
            arguments.output,
            model=arguments.model,
            layers=arguments.layers,
            experts=arguments.experts,
            codecs=arguments.codecs,
            verify_hash=not arguments.skip_hash_verification,
            progress=lambda message: print(message, flush=True),
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if summary["blocking_failures"] == 0 else 2
    raise AssertionError(arguments.command)


if __name__ == "__main__":
    sys.exit(main())

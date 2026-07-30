"""Command-line interface for model inspection, validation, and trace checks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import unittest

from .corpus import load_screening_corpus, validate_split_config
from .gguf import read_gguf
from .pilot import PilotConfig, run_sealing_pilot
from .provenance import load_model_config, resolve_model_path
from .raw_capture import (
    AssemblyContract,
    assemble_raw_capture,
    load_raw_capture,
)
from .trace_v2 import (
    AUTHORITATIVE_MODEL_SHA256,
    QWEN_GEOMETRY,
    validate_trace as validate_trace_v2,
)
from .traces import QWEN36_35B_A3B_GEOMETRY, TraceDataset
from .workflow import run_real_weight_stage


PROJECT_ROOT = Path(__file__).resolve().parents[2]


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

    trace_v2 = subparsers.add_parser("trace-v2-check")
    trace_v2.add_argument("--manifest", required=True)
    trace_v2.add_argument(
        "--model-sha256", default=AUTHORITATIVE_MODEL_SHA256
    )
    trace_v2.add_argument(
        "--allow-incomplete-layers", action="store_true"
    )
    trace_v2.add_argument(
        "--allow-pending-callback-equivalence", action="store_true"
    )

    corpus = subparsers.add_parser("validate-corpus")
    corpus.add_argument(
        "--corpus",
        default=str(PROJECT_ROOT / "corpus" / "screening_sequences.jsonl"),
    )
    corpus.add_argument(
        "--splits",
        default=str(PROJECT_ROOT / "config" / "corpus_splits.json"),
    )

    assemble = subparsers.add_parser("assemble-raw-trace")
    assemble.add_argument("--raw", required=True)
    assemble.add_argument("--output", required=True)
    assemble.add_argument(
        "--capture-mode",
        choices=("compact", "calibration_full"),
        required=True,
    )
    assemble.add_argument(
        "--contract",
        required=True,
        help="JSON file with explicit graph semantics and callback comparison.",
    )
    assemble.add_argument(
        "--diagnostic",
        action="store_true",
        help="Permit pending callback equivalence; output is not scientific.",
    )
    assemble.add_argument(
        "--allow-external-model-verification",
        action="store_true",
        help="Accept a raw capture that relied on the recorded external hash.",
    )

    for command_name in ("run-sealing-pilot", "resume-sealing-pilot"):
        pilot = subparsers.add_parser(command_name)
        pilot.add_argument("--model", required=True)
        pilot.add_argument("--manifest", required=True)
        pilot.add_argument("--calibration-manifest", required=True)
        pilot.add_argument(
            "--corpus",
            default=str(PROJECT_ROOT / "corpus" / "screening_sequences.jsonl"),
        )
        pilot.add_argument(
            "--splits",
            default=str(PROJECT_ROOT / "config" / "corpus_splits.json"),
        )
        pilot.add_argument("--output", required=True)
        pilot.add_argument("--ranks", type=_integers, default=(0, 4, 8, 16, 32, 64))
        pilot.add_argument(
            "--coefficient-precisions", type=_integers, default=(64, 16)
        )
        pilot.add_argument(
            "--basis-methods",
            type=_strings,
            default=(
                "activation_pca",
                "residual_svd",
                "joint_greedy",
                "random_control",
            ),
        )
        pilot.add_argument(
            "--codecs", type=_strings, default=("high2_centered",)
        )
        pilot.add_argument(
            "--target-dtype", choices=("float16", "float32"), default="float32"
        )
        pilot.add_argument("--seed", type=int, default=20260729)
        pilot.add_argument(
            "--residual-basis-sample-rows",
            type=int,
            default=64,
            help=(
                "Deterministic expert-spread residual rows per "
                "layer/projection basis (default: 64)."
            ),
        )
        pilot.add_argument("--working-set-gib", type=float, default=22.0)
        pilot.add_argument("--minimum-available-gib", type=float, default=6.0)
        pilot.add_argument("--maximum-page-faults-per-group", type=int)
        pilot.add_argument(
            "--max-new-groups",
            type=int,
            help="Operational checkpoint limit; excluded from the scientific fingerprint.",
        )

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


def command_validate_corpus(corpus: str, splits: str) -> int:
    records = load_screening_corpus(corpus)
    configured = json.loads(Path(splits).read_text(encoding="utf-8"))
    validate_split_config(records, configured)
    counts = {
        split: sum(record.split == split for record in records)
        for split in ("train", "validation", "test")
    }
    print(
        json.dumps(
            {
                "status": "pass",
                "sequences": len(records),
                "split_counts": counts,
                "content_sha256": {
                    record.sequence_id: record.content_sha256
                    for record in records
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def command_assemble_raw(arguments: argparse.Namespace) -> int:
    contract_raw = json.loads(
        Path(arguments.contract).read_text(encoding="utf-8")
    )
    contract = AssemblyContract(
        callback_comparison=dict(contract_raw["callback_comparison"]),
        routing_weight_normalization_scaling_point=str(
            contract_raw["routing_weight_normalization_scaling_point"]
        ),
        gate_up_fusion_semantics=str(
            contract_raw["gate_up_fusion_semantics"]
        ),
        swiglu_materialization_semantics=str(
            contract_raw["swiglu_materialization_semantics"]
        ),
        down_reduction_semantics=str(
            contract_raw["down_reduction_semantics"]
        ),
        target_output_dtype=str(contract_raw["target_output_dtype"]),
        build_flags=tuple(map(str, contract_raw["build_flags"])),
    )
    raw = load_raw_capture(
        arguments.raw,
        require_tool_hash_verification=(
            not arguments.allow_external_model_verification
        ),
    )
    manifest = assemble_raw_capture(
        raw,
        arguments.output,
        capture_mode=arguments.capture_mode,
        contract=contract,
        scientific=not arguments.diagnostic,
    )
    validation = validate_trace_v2(
        manifest,
        expected_model_sha256=AUTHORITATIVE_MODEL_SHA256,
        expected_geometry=QWEN_GEOMETRY,
        require_callback_equivalence=not arguments.diagnostic,
    )
    print(
        json.dumps(
            {
                "manifest": str(manifest),
                "validation": asdict(validation),
                "scientific": not arguments.diagnostic,
            },
            indent=2,
            sort_keys=True,
            default=list,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "inspect-model":
        return command_inspect(arguments.model)
    if arguments.command == "self-test":
        return command_self_test()
    if arguments.command == "validate-corpus":
        return command_validate_corpus(arguments.corpus, arguments.splits)
    if arguments.command == "trace-v2-check":
        validation = validate_trace_v2(
            arguments.manifest,
            expected_model_sha256=arguments.model_sha256,
            expected_geometry=QWEN_GEOMETRY,
            require_complete_layers=not arguments.allow_incomplete_layers,
            require_callback_equivalence=(
                not arguments.allow_pending_callback_equivalence
            ),
        )
        print(
            json.dumps(
                asdict(validation),
                indent=2,
                sort_keys=True,
                default=list,
            )
        )
        return 0
    if arguments.command == "assemble-raw-trace":
        return command_assemble_raw(arguments)
    if arguments.command in {"run-sealing-pilot", "resume-sealing-pilot"}:
        if arguments.working_set_gib <= 0 or arguments.minimum_available_gib <= 0:
            raise SystemExit("memory budgets must be positive")
        split_config = json.loads(
            Path(arguments.splits).read_text(encoding="utf-8")
        )
        config = PilotConfig(
            run_dir=Path(arguments.output),
            model_path=Path(arguments.model),
            compact_manifest=Path(arguments.manifest),
            calibration_manifest=Path(arguments.calibration_manifest),
            corpus_path=Path(arguments.corpus),
            split_config=split_config,
            ranks=arguments.ranks,
            coefficient_precisions=arguments.coefficient_precisions,
            basis_methods=arguments.basis_methods,
            codecs=arguments.codecs,
            target_dtype=arguments.target_dtype,
            seed=arguments.seed,
            residual_basis_sample_rows=(
                arguments.residual_basis_sample_rows
            ),
            working_set_budget_bytes=int(arguments.working_set_gib * 1024**3),
            minimum_system_available_bytes=int(
                arguments.minimum_available_gib * 1024**3
            ),
            maximum_page_faults_per_group=(
                arguments.maximum_page_faults_per_group
            ),
        )
        result = run_sealing_pilot(
            config, max_new_groups=arguments.max_new_groups
        )
        print(json.dumps(asdict(result), indent=2, sort_keys=True, default=str))
        return 0 if result.status not in {"blocked", "soundness_failure"} else 2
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
                asdict(dataset.validate()),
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

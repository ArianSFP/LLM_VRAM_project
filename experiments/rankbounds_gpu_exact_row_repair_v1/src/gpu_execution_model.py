"""Auditable intended-runtime call graph for GPU-only exact-row repair.

This is an execution contract, not a throughput result and not a compiled GPU
proof of concept.  It makes CPU/GPU responsibility explicit and fails closed
if expert arithmetic appears on the host call graph.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal

try:
    from .traffic_accounting import DownGeometry
except ImportError:
    from traffic_accounting import DownGeometry  # type: ignore


Device = Literal["CPU", "GPU", "DMA"]


@dataclass(frozen=True)
class CallGraphNode:
    name: str
    device: Device
    operation: str
    expert_arithmetic: bool
    allowed_host_role: str | None = None


@dataclass(frozen=True)
class NoCpuMatmulAudit:
    passed: bool
    checked_nodes: int
    violations: tuple[str, ...]
    rule: str = "all expert matrix/vector arithmetic, aggregation, and repair must execute on GPU"


def no_cpu_matmul_audit(nodes: Iterable[CallGraphNode]) -> NoCpuMatmulAudit:
    """Reject any CPU node that computes expert or hidden-state arithmetic."""

    items = tuple(nodes)
    forbidden_operation_markers = (
        "matmul",
        "matvec",
        "matrix-vector",
        " row dot",
        "basis dot",
        "routed aggregation",
        "routing reduction",
        "residual add",
        "hidden-state repair",
        "authoritative output computation",
    )
    violations = tuple(
        f"{node.name}: {node.operation}"
        for node in items
        if node.device == "CPU"
        and (
            node.expert_arithmetic
            or any(marker in node.operation.lower() for marker in forbidden_operation_markers)
        )
    )
    return NoCpuMatmulAudit(not violations, len(items), violations)


DEFAULT_CALL_GRAPH: tuple[CallGraphNode, ...] = (
    CallGraphNode("select_offsets", "CPU", "translate compacted row IDs to immutable file offsets", False, "offset selection"),
    CallGraphNode("page_cache", "CPU", "lookup/cache fixed residual pages and extents", False, "page/cache metadata"),
    CallGraphNode("pack_dma", "CPU", "gather opaque row bytes into pinned staging buffers", False, "row packing"),
    CallGraphNode("async_h2d", "DMA", "copy packed residual symbols and descriptors", False),
    CallGraphNode("lowbit_down", "GPU", "P2/base DOWN matrix-vector products for all eight experts", True),
    CallGraphNode("interval_bound", "GPU", "blockwise residual radii and rounding-cell tests", True),
    CallGraphNode("ambiguity_compaction", "GPU", "bit mask, prefix sum, and coordinate compaction", False),
    CallGraphNode("d4_d6_refinement", "GPU", "signed sparse-row residual matrix-vector products", True),
    CallGraphNode("q8_sparse_row", "GPU", "authoritative Q8_0 sparse-row matrix-vector products", True),
    CallGraphNode("routed_aggregation", "GPU", "ordered routing reduction across eight experts", True),
    CallGraphNode("residual_add_scatter", "GPU", "authoritative z addition and repaired-word scatter", True),
    CallGraphNode("counter_return", "DMA", "return counters/masks/timing metadata only", False),
)


@dataclass(frozen=True)
class KernelContract:
    kernel_id: str
    name: str
    launch_scope: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    arithmetic: str
    resident_inputs: tuple[str, ...]
    streamed_inputs: tuple[str, ...]
    synchronization_after: str
    fail_closed_condition: str


KERNEL_CONTRACTS: tuple[KernelContract, ...] = (
    KernelContract(
        "K1",
        "low_bit_down_matvec",
        "one cooperative launch per layer",
        ("eight exact float32 down activations x[e,512]", "resident P2 prefixes", "resident Q8_0 binary16 weight scales"),
        ("eight low-bit expert outputs [8,2048]", "authoritative dynamic-Q8_0 activation codes/scales for K5"),
        "pinned dynamic-Q8_0 activation quantization plus 8 * 2048 * 512 base coefficient products",
        ("P2 symbols", "Q8_0 weight scale bits"),
        (),
        "device event consumed by K2/K6; no host value synchronization",
        "missing resident block, nonfinite activation, or activation-quantizer contract mismatch blocks Grade C",
    ),
    KernelContract(
        "K2",
        "block_norm_bound_and_rounding_cell",
        "one launch per layer and refinement stage",
        ("current centres", "upward row-tail norms", "activation block norms", "routing weights", "rounding-cell metadata"),
        ("outward lower/upper endpoints", "2048 seal predicates", "slack diagnostics"),
        "8 * 2048 * (512/B) norm products/sums plus 2048 exact cell tests",
        ("upward norm database", "target dtype/cell rules"),
        (),
        "device dependency into K3",
        "metadata decode failure, underflow flag, or nonfinite endpoint leaves row ambiguous",
    ),
    KernelContract(
        "K3",
        "ambiguity_mask_compaction",
        "one launch per layer and refinement stage, never per row",
        ("2048 seal predicates",),
        ("2048-bit mask", "stable authoritative-order row list", "row count"),
        "64 mask words plus bounded device scan/compaction",
        (),
        (),
        "copy only the count to the DMA scheduler when a host fetch decision is required",
        "overflow or unstable ordering aborts the layer repair",
    ),
    KernelContract(
        "K4",
        "signed_d4_d6_sparse_row_refinement",
        "one cooperative launch per layer for D4 and one for D6 when survivors exist",
        ("compacted rows", "packed two-bit band for all eight experts", "x", "routing weights", "tail norms"),
        ("updated centres", "reduced radii", "stage containment flags"),
        "survivors * 8 * 512 signed correction products, ordered routing reduction on GPU",
        ("P2/scales", "x", "routing weights", "tail norm metadata"),
        ("D4 or D6 packed row bands",),
        "DMA-completion event then device dependency into K2",
        "missing expert row or failed band authentication leaves coordinate unresolved",
    ),
    KernelContract(
        "K5",
        "authoritative_q8_sparse_row_matvec",
        "one cooperative launch per layer when D6 survivors exist",
        ("D6 survivor rows", "final two-bit band", "resident P2", "cached D4/D6", "exact Q8 weight scales", "authoritative dynamic-Q8_0 activation codes/scales from K1"),
        ("eight authoritative expert row dots", "backend-order audit flags"),
        "survivors * 8 * 512 authoritative Q8_0 products in the pinned backend order",
        ("P2/scales", "x", "D4/D6 bands retained for survivors"),
        ("final two-bit residual band",),
        "DMA-completion event then device dependency into K6",
        "any absent/corrupt row aborts authoritative output; no approximate substitution",
    ),
    KernelContract(
        "K6",
        "routed_aggregation_residual_add_scatter",
        "one cooperative launch per layer/stage; may be fused with K2 where proven equivalent",
        ("expert outputs/corrections", "routing weights in captured order", "z[2048]", "sealed/repaired masks"),
        ("complete authoritative hidden vector", "mixed-vector equality audit digest"),
        "ordered eight-expert reduction, pinned residual-add order, target-dtype store, repaired scatter",
        ("z", "routing weights", "sealed centre words"),
        (),
        "layer-completion event before the next layer consumes the hidden state",
        "unaccounted coordinate, overlap, or missing repaired word aborts continuation",
    ),
)


def validate_kernel_launch_contracts(
    kernels: Iterable[KernelContract] = KERNEL_CONTRACTS,
) -> tuple[str, ...]:
    """Return violations of the no-per-row-launch contract."""

    violations: list[str] = []
    for kernel in kernels:
        scope = kernel.launch_scope.lower()
        if "per row" in scope and "never per row" not in scope:
            violations.append(f"{kernel.kernel_id} declares a per-row launch")
        if "layer" not in scope:
            violations.append(f"{kernel.kernel_id} lacks a layer-scoped launch")
    return tuple(violations)


def arithmetic_counts(
    *,
    block_width: int,
    d4_rows: int,
    d6_rows: int,
    q8_rows: int,
    geometry: DownGeometry = DownGeometry(),
) -> dict[str, int]:
    """Deterministic operation geometry, not measured timing or throughput."""

    for name, value in (("block_width", block_width), ("d4_rows", d4_rows), ("d6_rows", d6_rows), ("q8_rows", q8_rows)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if block_width == 0 or geometry.input_columns % block_width:
        raise ValueError("block_width must be a positive divisor of input_columns")
    if not geometry.output_rows >= d4_rows >= d6_rows >= q8_rows:
        raise ValueError("stage survivor counts must be monotone")
    return {
        "k1_coefficient_products": geometry.selected_experts * geometry.output_rows * geometry.input_columns,
        "k2_norm_terms_r0": geometry.selected_experts * geometry.output_rows * (geometry.input_columns // block_width),
        "k4_d4_coefficient_products": d4_rows * geometry.selected_experts * geometry.input_columns,
        "k4_d6_coefficient_products": d6_rows * geometry.selected_experts * geometry.input_columns,
        "k5_q8_coefficient_products": q8_rows * geometry.selected_experts * geometry.input_columns,
        "k6_full_coordinate_route_terms": geometry.output_rows * geometry.selected_experts,
        "k6_residual_additions": geometry.output_rows,
    }


def execution_manifest() -> dict[str, object]:
    audit = no_cpu_matmul_audit(DEFAULT_CALL_GRAPH)
    launch_violations = validate_kernel_launch_contracts()
    return {
        "schema": "rankbounds-gpu-execution-model-v1",
        "status": "contract_only_not_benchmarked",
        "gpu_proof_of_concept_executed": False,
        "production_throughput_claimed": False,
        "call_graph": [asdict(item) for item in DEFAULT_CALL_GRAPH],
        "kernels": [asdict(item) for item in KERNEL_CONTRACTS],
        "no_cpu_matmul_audit": asdict(audit),
        "launch_contract_violations": list(launch_violations),
        "contract_valid": audit.passed and not launch_violations,
        "synchronization_policy": [
            "GPU events chain arithmetic kernels without host materialization",
            "host may receive compacted count/mask metadata only to schedule DMA",
            "each DMA stage records an event consumed by its layer-scoped GPU kernel",
            "next layer waits for complete mixed-vector merge, never an exact-state reset",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    document = execution_manifest()
    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0 if document["contract_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Audit source proof bytes and derive exact economic comparison baselines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from accounting import (
    COMPETITOR_ROWS,
    EXPERT_INTERMEDIATE_WIDTH,
    PAGE_BYTES,
    RESIDUAL_WIDTH,
    SELECTED_EXPERTS,
    VOCABULARY_ROWS,
    blocks_per_row,
    ceil_div,
    coarse_norm_logical_bytes,
    coarse_norm_value_count,
    complete_selected_down_packed_residual_bytes,
    complete_selected_down_q8_0_bytes,
    direct_d_pages_per_survivor,
    direct_d_stage_bytes_per_survivor,
    expert_major_stream_pages,
    packed_route_stream_pages,
    resident_base_score_interval_bytes,
    source_coarse_logical_bytes,
)


SOURCE_COMMIT = "2258680e8fe888429012ff5741b54bef45ef2144"
SOURCE_RESULT_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_SHA256 = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"
RUNTIME_TRAFFIC_SHA256 = "0476e2d8d54968ff129fb777d12b16d80b78edf5affc76c21b605276032fee5c"
GGUF_INVENTORY_SHA256 = "56a1b520a4ea07bda3b36e8f9f5f016024e7ed1e16568a52abf7f35a5d380ec7"
WIDTHS = (512, 256, 128, 64, 32)


class ByteAuditError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ByteAuditError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def read_csv_authenticated(path: Path, expected_sha: str) -> list[dict[str, str]]:
    require(path.is_file(), f"input is missing: {path}")
    require(sha256_file(path) == expected_sha, f"input SHA differs: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(rows, f"input CSV is empty: {path}")
    return rows


def _common(**updates: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": "proof_byte_audit",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "trace_sha": TRACE_SHA256,
        "split": "validation",
        "sequence": "aggregate",
        "token_position": "aggregate",
        "candidate": "runtime_shadow_candidate",
        "starting_width": "not_applicable",
        "current_width": "not_applicable",
        "action_path": "accounting_only",
        "norm_encoding": "not_applicable",
        "page_layout": "not_applicable",
        "D_stage": "not_applicable",
        "upper_factor_rank": "not_applicable",
        "evidence_grade": "authenticated_accounting",
        "complete_vocabulary_status": "not_applicable_accounting",
        "containment_status": "not_applicable_accounting",
        "test_opened_status": False,
    }
    row.update(updates)
    return row


def source_width_rows(source_rows: Iterable[Mapping[str, str]], width: int) -> list[Mapping[str, str]]:
    result = [
        row
        for row in source_rows
        if row.get("block_width") == str(width)
        and row.get("bound_family") == "runtime_candidate_major_norm_reads"
    ]
    require(len(result) == 32, f"source traffic row count differs for width {width}")
    return result


def build_accounting_rows(source_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    resident = resident_base_score_interval_bytes()
    for width in WIDTHS:
        selected = source_width_rows(source_rows, width)
        observed_logical = {int(row["logical_bytes"]) for row in selected}
        observed_values = {int(row["norm_values"]) for row in selected}
        observed_payload = {int(row["norm_payload_bytes"]) for row in selected}
        observed_base = {int(row["base_score_interval_bytes"]) for row in selected}
        expected_values = coarse_norm_value_count(width)
        expected_payload = coarse_norm_logical_bytes(width)
        expected_source = source_coarse_logical_bytes(width)
        require(observed_logical == {expected_source}, f"source logical bytes differ at width {width}")
        require(observed_values == {expected_values}, f"source norm count differs at width {width}")
        require(observed_payload == {expected_payload}, f"source norm payload differs at width {width}")
        require(observed_base == {resident}, f"source base interval bytes differ at width {width}")

        components = (
            ("selected_expert_norm_values", expected_payload, expected_payload, "static proof metadata"),
            ("base_score_binary64_interval_endpoints", resident, 0, "already produced and runtime-resident in shadow model"),
            ("candidate_data", 0, 0, "runtime candidate ID already exists"),
            ("runtime_x_e", 0, 0, "runtime activation already exists"),
            ("routing_weights", 0, 0, "runtime routing values already exist"),
            ("arithmetic_radii", 0, 0, "computed scalar terms; charge MACs, not proof bytes"),
            ("row_indices", 0, 0, "implicit ascending vocabulary order in contiguous streams"),
            ("headers", 0, 0, "not charged by source logical table; page-layout stage accounts separately"),
            ("checksums", 0, 0, "not charged by source logical table; static integrity metadata"),
            ("scales", 0, 0, "float32 norms require no decode scale"),
            ("alignment_and_padding", 0, 0, "logical accounting; physical pages reported separately"),
        )
        for component, source_bytes, corrected_bytes, reason in components:
            rows.append(
                _common(
                    starting_width=width,
                    current_width=width,
                    norm_encoding="float32_upward",
                    page_layout="source_logical_then_corrected_contract",
                    complete_vocabulary_status="complete_0_through_248319_exactly_once",
                    containment_status="accounting_identity_verified",
                    component=component,
                    source_charged_bytes=source_bytes,
                    corrected_proof_database_bytes=corrected_bytes,
                    correction_bytes=corrected_bytes - source_bytes,
                    reason=reason,
                    value_count=expected_values if component == "selected_expert_norm_values" else 0,
                    bytes_per_value=4 if component == "selected_expert_norm_values" else 0,
                    blocks_per_row=blocks_per_row(width),
                )
            )
        rows.append(
            _common(
                starting_width=width,
                current_width=width,
                norm_encoding="float32_upward",
                page_layout="source_combined_logical",
                complete_vocabulary_status="complete_0_through_248319_exactly_once",
                containment_status="accounting_identity_verified",
                component="TOTAL_SOURCE_ACCOUNTING",
                source_charged_bytes=expected_source,
                corrected_proof_database_bytes=expected_payload,
                correction_bytes=-resident,
                reason="source total exactly reproduced; runtime-resident base-score endpoints removed",
                value_count=expected_values,
                bytes_per_value=4,
                blocks_per_row=blocks_per_row(width),
                source_pages_4k=int(selected[0]["pages_4k"]),
                corrected_pages_4k=packed_route_stream_pages(width),
                corrected_physical_bytes=packed_route_stream_pages(width) * PAGE_BYTES,
            )
        )
        rows.append(
            _common(
                starting_width=width,
                current_width=width,
                norm_encoding="float32_upward",
                page_layout="expert_major_cold_streams",
                complete_vocabulary_status="complete_0_through_248319_exactly_once",
                containment_status="accounting_identity_verified",
                component="TOTAL_CORRECTED_EXPERT_MAJOR_PHYSICAL",
                source_charged_bytes=int(selected[0]["pages_4k"]) * PAGE_BYTES,
                corrected_proof_database_bytes=expert_major_stream_pages(width) * PAGE_BYTES,
                correction_bytes=expert_major_stream_pages(width) * PAGE_BYTES - int(selected[0]["pages_4k"]) * PAGE_BYTES,
                reason="eight independently aligned selected-expert streams; shadow outputs excluded",
                value_count=expected_values,
                bytes_per_value=4,
                blocks_per_row=blocks_per_row(width),
                source_pages_4k=int(selected[0]["pages_4k"]),
                corrected_pages_4k=expert_major_stream_pages(width),
                corrected_physical_bytes=expert_major_stream_pages(width) * PAGE_BYTES,
            )
        )
        rows.append(
            _common(
                starting_width=width,
                current_width=width,
                norm_encoding="float32_upward",
                page_layout="route_bundle_packed_projection",
                complete_vocabulary_status="complete_0_through_248319_exactly_once",
                containment_status="accounting_identity_verified",
                component="TOTAL_CORRECTED_PACKED_PHYSICAL",
                source_charged_bytes=int(selected[0]["pages_4k"]) * PAGE_BYTES,
                corrected_proof_database_bytes=packed_route_stream_pages(width) * PAGE_BYTES,
                correction_bytes=packed_route_stream_pages(width) * PAGE_BYTES
                - int(selected[0]["pages_4k"]) * PAGE_BYTES,
                reason="explicit route-bundle packing projection; runtime-resident shadow outputs excluded",
                value_count=expected_values,
                bytes_per_value=4,
                blocks_per_row=blocks_per_row(width),
                source_pages_4k=int(selected[0]["pages_4k"]),
                corrected_pages_4k=packed_route_stream_pages(width),
                corrected_physical_bytes=packed_route_stream_pages(width) * PAGE_BYTES,
            )
        )
    return rows


def _baseline_row(
    name: str,
    *,
    logical_bytes: int,
    pages_expert: int,
    pages_packed: int,
    extents_expert: int,
    macs: int,
    static_dependency: str,
    state_repair: bool,
    assumptions: str,
    coefficient_payload_bytes: int | None = None,
    scale_bytes: int = 0,
) -> dict[str, Any]:
    return _common(
        economic_baseline=name,
        logical_bytes=logical_bytes,
        expert_major_pages_4k=pages_expert,
        expert_major_page_bytes=pages_expert * PAGE_BYTES,
        packed_pages_4k=pages_packed,
        packed_page_bytes=pages_packed * PAGE_BYTES,
        expert_major_extents_64k=extents_expert,
        expert_major_extent_bytes=extents_expert * 65_536,
        macs=macs,
        static_database_dependency=static_dependency,
        produces_state_repair=state_repair,
        assumptions=assumptions,
        coefficient_payload_bytes=(logical_bytes if coefficient_payload_bytes is None else coefficient_payload_bytes),
        scale_bytes=scale_bytes,
        header_bytes=0,
        interval_radius_bytes=0,
    )


def exact_baselines(inventory_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    matches = [
        row
        for row in inventory_rows
        if row.get("tensor_name") == "blk.39.ffn_down_exps.weight"
    ]
    require(len(matches) == 1, "final routed down tensor inventory row differs")
    tensor = matches[0]
    require(tensor.get("ggml_dimensions") == "512x2048x256", "final down tensor shape differs")
    require(tensor.get("ggml_type") == "Q8_0", "final down tensor type differs")
    require(int(tensor["encoded_bytes"]) == 285_212_672, "final down tensor bytes differ")
    per_expert_q8 = int(tensor["encoded_bytes"]) // 256
    q8 = complete_selected_down_q8_0_bytes()
    require(per_expert_q8 * SELECTED_EXPERTS == q8 == 8_912_896, "Q8_0 formula disagrees with GGUF inventory")
    matrix_macs = SELECTED_EXPERTS * RESIDUAL_WIDTH * EXPERT_INTERMEDIATE_WIDTH

    six = complete_selected_down_packed_residual_bytes(6)
    six_per = six // SELECTED_EXPERTS
    six_pages_expert = SELECTED_EXPERTS * ceil_div(six_per, PAGE_BYTES)
    six_extents_expert = SELECTED_EXPERTS * ceil_div(six_per, 65_536)
    q8_pages_expert = SELECTED_EXPERTS * ceil_div(per_expert_q8, PAGE_BYTES)
    q8_extents_expert = SELECTED_EXPERTS * ceil_div(per_expert_q8, 65_536)

    result = [
        _baseline_row(
            "complete_six_bit_final_down_residual",
            logical_bytes=six,
            pages_expert=six_pages_expert,
            pages_packed=ceil_div(six, PAGE_BYTES),
            extents_expert=six_extents_expert,
            macs=matrix_macs,
            static_dependency="declared_packed_residual_stream",
            state_repair=True,
            assumptions="6 packed bits/coefficient plus one binary64 scale per expert; no proof interval metadata",
            coefficient_payload_bytes=6_291_456,
            scale_bytes=64,
        ),
        _baseline_row(
            "complete_q8_0_final_down",
            logical_bytes=q8,
            pages_expert=q8_pages_expert,
            pages_packed=ceil_div(q8, PAGE_BYTES),
            extents_expert=q8_extents_expert,
            macs=matrix_macs,
            static_dependency="authoritative_GGUF_final_down_expert_slices",
            state_repair=True,
            assumptions="Q8_0: 34 bytes per 32 values; authenticated tensor inventory",
            coefficient_payload_bytes=8_388_608,
            scale_bytes=524_288,
        ),
    ]
    for stage in ("D4", "D6", "DEXACT"):
        logical = direct_d_stage_bytes_per_survivor(stage)
        pages_expert = direct_d_pages_per_survivor(stage, layout="expert_major_random_rows")
        pages_packed = direct_d_pages_per_survivor(stage, layout="route_bundle")
        result.append(
            _baseline_row(
                f"{stage}_all_survivors_per_survivor",
                logical_bytes=logical,
                pages_expert=pages_expert,
                pages_packed=pages_packed,
                extents_expert=SELECTED_EXPERTS if logical else 0,
                macs=SELECTED_EXPERTS * EXPERT_INTERMEDIATE_WIDTH,
                static_dependency="candidate_major_direct_D_database",
                state_repair=False,
                assumptions="one candidate/competitor row across eight experts; proof only, no hidden-state repair",
                coefficient_payload_bytes=(
                    2_048 if stage == "D4" else 3_072 if stage == "D6" else 65_536
                ),
                scale_bytes=64 if stage in {"D4", "D6"} else 0,
            )
        )
    for encoding, bytes_per_norm in (("float32_upward", 4), ("float16_upward_projection", 2)):
        logical = coarse_norm_logical_bytes(512, bytes_per_norm=bytes_per_norm)
        pages_expert = expert_major_stream_pages(512, bytes_per_norm=bytes_per_norm)
        pages_packed = packed_route_stream_pages(512, bytes_per_norm=bytes_per_norm)
        result.append(
            _baseline_row(
                f"width_512_{encoding}_coarse_scan",
                logical_bytes=logical,
                pages_expert=pages_expert,
                pages_packed=pages_packed,
                extents_expert=SELECTED_EXPERTS
                * ceil_div(COMPETITOR_ROWS * bytes_per_norm, 65_536),
                macs=coarse_norm_value_count(512),
                static_dependency="candidate_major_direct_pair_norm_database",
                state_repair=False,
                assumptions="all 248319 competitors, eight selected experts; base scores runtime-resident and uncharged",
            )
        )
    return result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def run(repo: Path, work_dir: Path) -> dict[str, Any]:
    repo = repo.resolve(strict=True)
    work = work_dir.resolve(strict=True)
    source = repo / "experiments" / "rankbounds_candidate_major_direct_pair_v1"
    baseline_path = work / "artifacts" / "baseline_reproduction.json"
    require(baseline_path.is_file(), "baseline reproduction must run first")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    require(baseline.get("status") == "pass" and baseline.get("source_commit") == SOURCE_COMMIT, "baseline authentication differs")
    traffic_path = source / "runs" / "validation" / "tables" / "runtime_traffic.csv"
    inventory_path = source / "artifacts" / "gguf_tensor_inventory.csv"
    source_rows = read_csv_authenticated(traffic_path, RUNTIME_TRAFFIC_SHA256)
    inventory_rows = read_csv_authenticated(inventory_path, GGUF_INVENTORY_SHA256)
    accounting_rows = build_accounting_rows(source_rows)
    baselines = exact_baselines(inventory_rows)

    width512_source = source_coarse_logical_bytes(512)
    width512_corrected = coarse_norm_logical_bytes(512)
    width32_source = source_coarse_logical_bytes(32)
    width32_corrected = coarse_norm_logical_bytes(32)
    summary = {
        "schema": "rankbounds-adaptive-proof-byte-audit-v1",
        "status": "complete",
        "source_commit": SOURCE_COMMIT,
        "source_result_commit": SOURCE_RESULT_COMMIT,
        "model_sha256": MODEL_SHA256,
        "trace_sha256": TRACE_SHA256,
        "test_opened": False,
        "source_width_512_logical_bytes": width512_source,
        "corrected_width_512_proof_bytes": width512_corrected,
        "source_width_32_logical_bytes": width32_source,
        "corrected_width_32_proof_bytes": width32_corrected,
        "runtime_resident_base_score_bytes_removed": resident_base_score_interval_bytes(),
        "complete_six_bit_residual_logical_bytes": complete_selected_down_packed_residual_bytes(6),
        "complete_six_bit_residual_coefficient_payload_bytes": 6_291_456,
        "complete_six_bit_residual_scale_bytes": 64,
        "complete_q8_0_final_down_logical_bytes": complete_selected_down_q8_0_bytes(),
        "accounting_identity_failures": 0,
        "source_inputs": {
            "runtime_traffic.csv": RUNTIME_TRAFFIC_SHA256,
            "gguf_tensor_inventory.csv": GGUF_INVENTORY_SHA256,
        },
    }
    run_dir = work / "runs" / "proof_byte_audit"
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    atomic_json(work / "artifacts" / "proof_byte_accounting.json", summary)
    atomic_json(run_dir / "summary.json", summary)
    atomic_json(
        run_dir / "resolved_config.json",
        {
            "schema": "rankbounds-adaptive-proof-byte-config-v1",
            "widths": list(WIDTHS),
            "source_base_score_convention": "two_binary64_endpoints_per_vocabulary_row",
            "corrected_base_score_charge": 0,
            "page_bytes": PAGE_BYTES,
            "test_opened": False,
        },
    )
    atomic_json(
        run_dir / "provenance.json",
        {
            "schema": "rankbounds-adaptive-proof-byte-provenance-v1",
            "source_commit": SOURCE_COMMIT,
            "inputs": summary["source_inputs"],
            "model_sha256": MODEL_SHA256,
            "test_payload_reads": 0,
        },
    )
    write_csv(run_dir / "tables" / "proof_byte_accounting.csv", accounting_rows)
    write_csv(run_dir / "tables" / "byte_accounting_audit.csv", accounting_rows)
    write_csv(run_dir / "tables" / "exact_repair_baselines.csv", baselines)
    atomic_text(
        run_dir / "STATUS.md",
        "# Proof-byte audit\n\nPASS — source byte identities and exact repair baselines verified.\n",
    )
    atomic_text(
        run_dir / "REPORT.md",
        "# Proof-byte audit report\n\n"
        f"The source width-512 total {width512_source:,} bytes comprised "
        f"{width512_corrected:,} bytes of proof norms plus "
        f"{resident_base_score_interval_bytes():,} bytes of duplicated, runtime-resident "
        "base-score interval endpoints. Under the corrected contract, only the proof "
        "metadata is charged. The exact selected-expert Q8_0 baseline is "
        f"{complete_selected_down_q8_0_bytes():,} bytes; the declared packed six-bit "
        f"residual baseline is {complete_selected_down_packed_residual_bytes(6):,} bytes.\n",
    )
    for child in ("plots", "checkpoints", "logs", "failures"):
        atomic_text(run_dir / child / "README.md", "No artifact required for this accounting stage.\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.repo_root, args.work_dir)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from cascade_study import (
    CascadeRefusal,
    MODEL_SHA256,
    SELECTED_CODEBOOK,
    run_cascade,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_summary(
    root: Path,
    run_id: str,
    summary: dict[str, object],
    tables: dict[str, list[dict[str, object]]],
) -> None:
    outputs: dict[str, str] = {}
    for name, rows in tables.items():
        outputs[f"tables/{name}"] = _write_csv(
            root / "runs" / run_id / "tables" / name, rows
        )
    summary = {**summary, "outputs": outputs}
    path = root / "runs" / run_id / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, sort_keys=True),
        encoding="utf-8",
    )


def _fixture(
    root: Path,
    *,
    tree_certified: bool,
    wrong_candidate_key: tuple[str, int] | None = None,
) -> None:
    for name in (
        "cascade_study.py",
        "progressive_dual.py",
        "scalar_lookup.py",
        "proof_atlas.py",
        "vocabulary_tree.py",
        "signed_block_tree.py",
        "signed_block_study.py",
        "action_policy.py",
    ):
        path = root / "src" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# synthetic {name}\n", encoding="utf-8")
    progressive: list[dict[str, object]] = []
    scalar: list[dict[str, object]] = []
    atlas: list[dict[str, object]] = []
    tree: list[dict[str, object]] = []
    pages: list[dict[str, object]] = []
    signed: list[dict[str, object]] = []
    oracle: list[dict[str, object]] = []
    for sequence_index in range(4):
        sequence = f"val_sequence_{sequence_index:02d}"
        for position in range(8):
            key = (sequence, position)
            trace = hashlib.sha256(f"trace/{sequence}".encode()).hexdigest()
            route = hashlib.sha256(f"route/{key}".encode()).hexdigest()
            candidate = 1000 + sequence_index * 8 + position
            correct = key != wrong_candidate_key
            for k in (2, 8):
                progressive.append(
                    {
                        "run_id": "progressive_dual",
                        "model_sha": MODEL_SHA256,
                        "trace_sha": trace,
                        "split": "validation",
                        "sequence": sequence,
                        "token_position": position,
                        "route_signature": route,
                        "candidate": candidate,
                        "competitor_or_node": f"shadow_top_{k}",
                        "expert": "selected_8",
                        "evidence_grade": "grade_b",
                        "representation": "direct_D_progressive_cascade",
                        "precision_stage": 8,
                        "block_size": 16,
                        "codebook": "",
                        "atlas_cell": "",
                        "tree_depth": -1,
                        "static_database_bytes": 1000,
                        "runtime_bytes": 1024 * k,
                        "containment_status": "contained",
                        "k_competitors": k,
                        "candidate_correct_continuous": correct,
                        "topk_pair_clear_exact_D": True,
                        "topk_progressive_clear": True,
                        "full_vocabulary_status": "incomplete",
                        "pages_4k": k,
                        "extents_64k": k,
                        "exact_D_fallback": False,
                        "expert_weight_fallback": False,
                        "minimum_certificate_slack": 0.25,
                        "false_certificate": False,
                        "test_opened": False,
                    }
                )
            for depth in range(1, 5):
                scalar.append(
                    {
                        "run_id": "scalar_lookup",
                        "model_sha": MODEL_SHA256,
                        "trace_sha": trace,
                        "split": "validation",
                        "sequence": sequence,
                        "token_position": position,
                        "route_signature": route,
                        "candidate": candidate,
                        "competitor_or_node": "shadow_top_2",
                        "expert": "selected_8",
                        "evidence_grade": "grade_b",
                        "representation": "scalar_lookup_token_clearance",
                        "precision_stage": depth,
                        "block_size": 8,
                        "codebook": SELECTED_CODEBOOK,
                        "atlas_cell": "",
                        "tree_depth": -1,
                        "static_database_bytes": 2000,
                        "runtime_bytes": depth * 256,
                        "containment_status": "contained",
                        "top2_clear": depth >= 2,
                        "minimum_margin_lower": 0.25 if depth >= 2 else -0.25,
                        "pages_4k": 1,
                        "test_opened": False,
                    }
                )
            atlas.append(
                {
                    "run_id": "proof_atlas",
                    "model_sha": MODEL_SHA256,
                    "trace_sha": trace,
                    "split": "validation",
                    "sequence": sequence,
                    "token_position": position,
                    "route_signature": route,
                    "candidate": candidate,
                    "competitor_or_node": "shadow_top_8",
                    "expert": "ordered_route_8",
                    "evidence_grade": "grade_b",
                    "representation": "train_only_atlas",
                    "precision_stage": "exact",
                    "block_size": 32,
                    "codebook": "",
                    "atlas_cell": "train_cell_000",
                    "tree_depth": -1,
                    "static_database_bytes": 3000,
                    "runtime_bytes": 4096,
                    "containment_status": "outside",
                    "retrieval_hit": False,
                    "point_contained": False,
                    "interval_contained": False,
                    "cell_valid": True,
                    "certified": False,
                    "false_cell_retrieval": True,
                    "failure_reason": "route_mismatch",
                    "test_opened": False,
                }
            )
            certificate = tree_certified and correct
            tree.append(
                {
                    "schema": "tree-v1",
                    "run_id": "vocabulary_tree",
                    "evidence_grade": (
                        "grade_b2" if certificate else "grade_b_incomplete"
                    ),
                    "split": "validation",
                    "token_key": f"validation/{sequence}/{position:03d}",
                    "sequence_id": sequence,
                    "token_position": position,
                    "route_signature": route,
                    "candidate_id": candidate,
                    "candidate_source": "shadow",
                    "candidate_interval_center": 1.0,
                    "candidate_interval_radius": 0.01,
                    "candidate_lower": 0.99,
                    "candidate_nominal_score": 1.0,
                    "candidate_nominal_contained": True,
                    "direct_residual_tail_contained": True,
                    "candidate_t_records_used": 8,
                    "candidate_t_records_missing": 0,
                    "total_vocabulary_rows": 248320,
                    "total_competitors": 248319,
                    "visited_nodes": 20,
                    "nodes_eliminated": 10,
                    "tokens_eliminated_by_nodes": 200000,
                    "leaves_refined": 4,
                    "exact_rows_refined": 100,
                    "tokens_eliminated_by_exact_row_bound": 48319,
                    "surviving_competitors": 0 if certificate else 1,
                    "all_competitors_accounted": True,
                    "complete_vocabulary_covered": certificate,
                    "full_vocabulary_elimination_status": (
                        "complete" if certificate else "incomplete"
                    ),
                    "certificate": certificate,
                    "grade_b2_claim": certificate,
                    "logical_pages_4k": 10,
                    "exact_D_survivor_rows_generated": 0,
                    "construction_used_label": False,
                    "test_opened": False,
                }
            )
            pages.append(
                {
                    "schema": "tree-v1",
                    "run_id": "vocabulary_tree",
                    "token_key": f"validation/{sequence}/{position:03d}",
                    "candidate_id": candidate,
                    "tree_node_records_read": 20,
                    "tree_node_pages_4k": 2,
                    "output_candidate_pages_4k": 1,
                    "output_leaf_pages_4k": 3,
                    "candidate_t_records_read": 8,
                    "candidate_t_pages_4k": 2,
                    "residual_metadata_records_read": 8,
                    "residual_metadata_pages_4k": 2,
                    "total_logical_pages_4k": 10,
                    "page_size_bytes": 4096,
                    "accounting_scope": "logical",
                    "test_opened": False,
                }
            )
            for competitor_rank in (1, 2):
                signed.append(
                    {
                        "run_id": "signed_block_refinement",
                        "model_sha": MODEL_SHA256,
                        "trace_sha": trace,
                        "split": "validation",
                        "sequence": sequence,
                        "token_position": position,
                        "route_signature": route,
                        "candidate": candidate,
                        "competitor_or_vocabulary_node": (
                            2000 + competitor_rank
                        ),
                        "expert": "ordered_route_of_8",
                        "evidence_grade": "grade_b",
                        "representation": "signed_block",
                        "precision_stage": "4bit_plus_endpoints",
                        "block_size": 64,
                        "codebook": "",
                        "atlas_cell": "",
                        "tree_depth": 3,
                        "static_database_bytes": 98304,
                        "runtime_bytes": 2688,
                        "containment_status": "contained",
                        "policy": "deficit_reduction_per_byte",
                        "competitor_rank": competitor_rank,
                        "final_pair_clear": (
                            correct or competitor_rank == 2
                        ),
                        "coordinate_blocks_refined": (
                            1 if competitor_rank == 1 else 0
                        ),
                        "pages_4k": 8,
                        "macs": 4096,
                        "false_certificate": False,
                        "containment_failures": 0,
                        "test_opened": False,
                    }
                )
            oracle.append(
                {
                    "run_id": "signed_block_refinement",
                    "model_sha": MODEL_SHA256,
                    "trace_sha": trace,
                    "split": "validation",
                    "sequence": sequence,
                    "token_position": position,
                    "route_signature": route,
                    "candidate": candidate,
                    "competitor_or_vocabulary_node": 2001,
                    "expert": "ordered_route_of_8",
                    "evidence_grade": "grade_b",
                    "representation": "signed_block_regret",
                    "precision_stage": "4bit_plus_endpoints",
                    "block_size": 64,
                    "codebook": "",
                    "atlas_cell": "",
                    "tree_depth": 3,
                    "static_database_bytes": 98304,
                    "runtime_bytes": 2688,
                    "containment_status": "contained",
                    "policy": "deficit_reduction_per_byte",
                    "competitor_rank": 1,
                    "action_ordinal": 1,
                    "absolute_lower_gain_regret": 0.0,
                    "normalized_regret": 0.0,
                    "test_opened": False,
                }
            )

    _write_summary(
        root,
        "progressive_dual",
        {
            "status": "pass",
            "model_sha256": MODEL_SHA256,
            "tokens": {"validation": 32, "train": 64},
            "soundness": {
                "false_certificates": 0,
                "pair_containment_failures": 0,
                "hidden_containment_failures": 0,
                "high_precision_audit_failures": 0,
            },
            "source_run_id": "dual_pilot_k8",
            "new_method_test_opened": False,
        },
        {"dual_precision_first_clear.csv": progressive},
    )
    _write_summary(
        root,
        "activation_codebooks",
        {
            "status": "pass",
            "train_tokens": 64,
            "validation_tokens": 32,
            "train_activation_vectors": 512,
            "validation_activation_vectors": 256,
            "labels_used": False,
            "containment_failures": 0,
            "false_certificates": 0,
            "best_reconstruction_only": {
                "codebook": SELECTED_CODEBOOK
            },
            "database_static_bytes": 4000,
            "test_opened": False,
        },
        {
            "activation_codebook_results.csv": [
                {
                    "run_id": "activation_codebooks",
                    "model_sha": MODEL_SHA256,
                    "trace_sha": hashlib.sha256(b"validation").hexdigest(),
                    "split": "validation",
                    "sequence": "aggregate_4_sequences",
                    "token_position": "",
                    "route_signature": "aggregate",
                    "candidate": "",
                    "competitor_or_vocabulary_node": "",
                    "expert": "aggregate",
                    "evidence_grade": "grade_b",
                    "representation": "residual_product_vq",
                    "precision_stage": "rvq_stage_4",
                    "block_size": 8,
                    "codebook": SELECTED_CODEBOOK,
                    "atlas_cell": "",
                    "tree_depth": "",
                    "static_database_bytes": 4000,
                    "runtime_bytes": 128,
                    "containment_status": "contained",
                    "containment_failures": 0,
                    "validation_vectors_used_for_training": 0,
                    "test_vectors_used": 0,
                    "test_opened": False,
                }
            ]
        },
    )
    _write_summary(
        root,
        "scalar_lookup",
        {
            "status": "pass",
            "models": [SELECTED_CODEBOOK],
            "validation_tokens": 32,
            "containment_failures": 0,
            "false_certificates": 0,
            "scalar_database_static_bytes": 5000,
            "new_method_test_opened": False,
        },
        {"scalar_lookup_token_results.csv": scalar},
    )
    _write_summary(
        root,
        "proof_atlas",
        {
            "status": "pass",
            "validation_tokens": 32,
            "static_bytes": 3000,
            "containment_failures": 0,
            "false_certificates": 0,
            "new_method_test_opened": False,
        },
        {"proof_atlas_results.csv": atlas},
    )
    _write_summary(
        root,
        "vocabulary_tree",
        {
            "status": "pass",
            "model_sha256": MODEL_SHA256,
            "tree": {"block_size": 32},
            "soundness": {
                "candidate_nominal_containment_failures": 0,
                "direct_residual_tail_containment_failures": 0,
                "full_competitor_accounting_failures": 0,
            },
            "new_method_test_opened": False,
        },
        {
            "vocabulary_tree_results.csv": tree,
            "vocabulary_tree_page_reads.csv": pages,
        },
    )
    _write_summary(
        root,
        "signed_block_refinement",
        {
            "status": "pass",
            "model_sha256": MODEL_SHA256,
            "tokens": 32,
            "best_screening_operating_point": {
                "policy": "deficit_reduction_per_byte",
                "block_width": 64,
                "top2_token_clear": (
                    32 if wrong_candidate_key is None else 31
                ),
            },
            "soundness": {
                "authentication_failures": 0,
                "containment_failures": 0,
                "false_certificates": 0,
            },
            "new_method_test_opened": False,
        },
        {
            "signed_block_tree.csv": signed,
            "oracle_action_regret.csv": oracle,
        },
    )


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_gate_failure_is_successful_honest_run(tmp_path: Path) -> None:
    _fixture(tmp_path, tree_certified=False)
    summary = run_cascade(work_dir=tmp_path)
    assert summary["status"] == "pass"
    assert summary["validation_gate_status"] == "fail"
    assert summary["grade_b2_certified_tokens"] == 0
    assert summary["cpu_exact_repair_required_tokens"] == 32
    assert summary["new_method_test_opened"] is False
    rows = _read_rows(
        tmp_path / "runs" / "combined_cascade" / "tables" / "repair_cascade.csv"
    )
    assert len(rows) == 32
    assert all(row["evidence_grade"].startswith("GRADE_B_") for row in rows)
    gate = json.loads(
        (
            tmp_path
            / "runs"
            / "combined_cascade"
            / "validation_gate.json"
        ).read_text(encoding="utf-8")
    )
    assert gate["status"] == "fail"
    assert "full_vocabulary_continuous_certification" in gate[
        "failed_thresholds"
    ]


def test_gate_can_pass_and_grade_b2_is_per_tree_token(tmp_path: Path) -> None:
    _fixture(tmp_path, tree_certified=True)
    summary = run_cascade(work_dir=tmp_path)
    assert summary["status"] == "pass"
    assert summary["validation_gate_status"] == "pass"
    assert summary["grade_b2_certified_tokens"] == 32
    rows = _read_rows(
        tmp_path / "runs" / "combined_cascade" / "tables" / "repair_cascade.csv"
    )
    assert all(row["evidence_grade"].startswith("GRADE_B2_") for row in rows)
    assert all(row["false_certificate"] == "False" for row in rows)


def test_duplicate_validation_key_refuses(tmp_path: Path) -> None:
    _fixture(tmp_path, tree_certified=False)
    path = (
        tmp_path
        / "runs"
        / "scalar_lookup"
        / "tables"
        / "scalar_lookup_token_results.csv"
    )
    rows = _read_rows(path)
    rows.append(dict(rows[0]))
    digest = _write_csv(path, rows)
    summary_path = tmp_path / "runs" / "scalar_lookup" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["outputs"]["tables/scalar_lookup_token_results.csv"] = digest
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(CascadeRefusal, match="duplicate scalar"):
        run_cascade(work_dir=tmp_path)


def test_tree_certificate_for_wrong_candidate_refuses(tmp_path: Path) -> None:
    _fixture(
        tmp_path,
        tree_certified=True,
        wrong_candidate_key=("val_sequence_00", 0),
    )
    tree_path = (
        tmp_path
        / "runs"
        / "vocabulary_tree"
        / "tables"
        / "vocabulary_tree_results.csv"
    )
    rows = _read_rows(tree_path)
    rows[0]["certificate"] = "True"
    rows[0]["complete_vocabulary_covered"] = "True"
    rows[0]["surviving_competitors"] = "0"
    digest = _write_csv(tree_path, rows)
    summary_path = tmp_path / "runs" / "vocabulary_tree" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["outputs"]["tables/vocabulary_tree_results.csv"] = digest
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(CascadeRefusal, match="false full-vocabulary"):
        run_cascade(work_dir=tmp_path)


def test_closed_test_row_refuses_before_join(tmp_path: Path) -> None:
    _fixture(tmp_path, tree_certified=False)
    path = (
        tmp_path
        / "runs"
        / "proof_atlas"
        / "tables"
        / "proof_atlas_results.csv"
    )
    rows = _read_rows(path)
    rows[0]["split"] = "test"
    digest = _write_csv(path, rows)
    summary_path = tmp_path / "runs" / "proof_atlas" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["outputs"]["tables/proof_atlas_results.csv"] = digest
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(CascadeRefusal, match="closed test split"):
        run_cascade(work_dir=tmp_path)


def test_expert_fallback_implies_exact_D_was_called(tmp_path: Path) -> None:
    _fixture(tmp_path, tree_certified=False)
    path = (
        tmp_path
        / "runs"
        / "progressive_dual"
        / "tables"
        / "dual_precision_first_clear.csv"
    )
    rows = _read_rows(path)
    target = next(row for row in rows if row["k_competitors"] == "8")
    target["exact_D_fallback"] = "False"
    target["expert_weight_fallback"] = "True"
    target["topk_pair_clear_exact_D"] = "False"
    digest = _write_csv(path, rows)
    summary_path = tmp_path / "runs" / "progressive_dual" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["outputs"]["tables/dual_precision_first_clear.csv"] = digest
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    result = run_cascade(work_dir=tmp_path)
    assert result["exact_dual_fallback_rate"] == pytest.approx(1 / 32)
    assert result["expert_weight_fallback_rate"] == pytest.approx(1 / 32)

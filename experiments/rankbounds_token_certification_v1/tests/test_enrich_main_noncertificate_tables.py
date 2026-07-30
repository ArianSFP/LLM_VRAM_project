from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import unittest


WORK_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = WORK_DIR / "scripts" / "enrich_main_noncertificate_tables.py"
SPEC = importlib.util.spec_from_file_location(
    "enrich_main_noncertificate_tables", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
enrichment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(enrichment)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _candidate_rows() -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {}
    for split in ("validation", "test"):
        rows: list[dict[str, object]] = []
        for rank in enrichment.RANKS:
            for index in range(32):
                correct = index < 20 + min(rank, 12) // 2
                rows.append(
                    {
                        "rank": rank,
                        "sequence_id": f"{split}_sequence_{index // 8}",
                        "token_position": index % 8,
                        "prompt_domain": f"{split}_domain_{index // 8}",
                        "exact_target_token": 1000 + index,
                        "shadow_candidate": (
                            1000 + index if correct else 2000 + index
                        ),
                        "candidate_correct": correct,
                        "exact_margin": 0.01 + index / 100.0,
                        "shadow_margin": 0.02 + (31 - index) / 100.0,
                        "worst_margin_error_competitor": 3000 + index,
                        "coefficient_bytes": rank * 64,
                        "basis_bytes": rank * 32,
                        "rank_bytes": rank * 96,
                        "rank_compute_seconds": 0.1 + rank / 100.0,
                        "top_k": {
                            k: correct or k >= 64 for k in enrichment.TOP_K_VALUES
                        },
                    }
                )
        result[split] = rows
    return result


class NonCertificateEnrichmentTests(unittest.TestCase):
    def test_descriptive_rows_leave_certificate_fields_blank(self) -> None:
        schemas = enrichment.load_table_schemas(WORK_DIR)
        run_id = "fixture_noncertificate"
        capture_sha = "f" * 64
        candidates = _candidate_rows()
        deciles = enrichment._build_margin_deciles(
            schemas, run_id, capture_sha, candidates
        )
        contexts = {
            (row["sequence_id"], int(row["token_position"])): 100
            + int(row["token_position"])
            for split_rows in candidates.values()
            for row in split_rows
        }
        hard = enrichment._build_hard_tokens(
            schemas, run_id, capture_sha, candidates, contexts
        )

        self.assertEqual(len(deciles), 280)
        self.assertGreater(len(hard), 0)
        for row in deciles:
            self.assertEqual(row["evidence_grade"], "empirical_shadow_agreement")
            self.assertEqual(row["certified_token_count"], "")
            self.assertEqual(row["unconditional_certification_rate"], "")
            self.assertEqual(row["conditional_certification_rate"], "")
            self.assertEqual(row["false_certificate_count"], "")
            self.assertEqual(row["mean_first_certification_rank"], "")
        for row in hard:
            self.assertEqual(row["certificate_slack"], "")
            self.assertEqual(row["first_certification_rank"], "")
            self.assertEqual(row["exact_repair_that_certifies"], "")
            self.assertEqual(row["total_repair_bytes"], "")
            if row["candidate_correct"] == "true":
                self.assertEqual(
                    row["blocking_reason"],
                    enrichment.OWNED_HARD_TOKEN_LOW_MARGIN_REASON,
                )
            else:
                self.assertEqual(
                    row["blocking_reason"],
                    enrichment.OWNED_HARD_TOKEN_MISMATCH_REASON,
                )

    def test_schema_refuses_grade_a_or_b_in_certificate_tables(self) -> None:
        schemas = enrichment.load_table_schemas(WORK_DIR)
        for grade in ("empirical_shadow_agreement", "nominal_vjp_oracle"):
            for table in (
                "rank_gain_per_byte",
                "bound_tightness",
                "error_budget",
                "basis_comparison",
                "coefficient_precision",
                "vocabulary_competitors",
                "approximation_scope_results",
            ):
                row = {column: "" for column in schemas[table]}
                row.update(
                    {
                        key: enrichment._fmt(value)
                        for key, value in enrichment._identity(
                            "fixture_noncertificate",
                            "f" * 64,
                            split="validation",
                            rank=0,
                            competitor_k=2,
                            evidence_grade=grade,
                        ).items()
                    }
                )
                with self.assertRaises(enrichment.ReportingContractError):
                    enrichment.validate_row(
                        table, row, "fixture_noncertificate"
                    )

    def test_nominal_sidecar_never_promotes_screen_to_certificate(self) -> None:
        rows = []
        for rank in enrichment.RANKS:
            for index in range(4):
                rows.append(
                    {
                        "rank": rank,
                        "nominal_bound": 1.0,
                        "nominal_tail_bound": 0.9,
                        "coefficient_contribution": 0.05,
                        "arithmetic_contribution": 0.01,
                        "backend_contribution": 0.04,
                        "actual_linearized_local_error": 0.2,
                        "sum_absolute_expert_local_error": 0.3,
                        "actual_whole_suffix_margin_error": 0.25,
                        "would_clear_shadow_margin": index == 0,
                    }
                )
        summary = enrichment._nominal_sidecar(rows)
        self.assertEqual(summary["evidence_grade"], "nominal_vjp_oracle")
        self.assertTrue(summary["screening_only"])
        self.assertFalse(summary["authoritative_backend_vjp"])
        for rank in enrichment.RANKS:
            item = summary["by_rank"][str(rank)]
            self.assertIsNone(item["rigorous_bound"])
            self.assertIsNone(item["certificate_rate"])

    def test_canonical_dry_run_is_read_only_and_fail_closed(self) -> None:
        run_dir = (
            WORK_DIR
            / "runs"
            / "20260730T124800Z_token_certification_pilot"
        )
        watched = sorted((run_dir / "tables").glob("*.csv"))
        watched.extend(
            [
                WORK_DIR
                / "runs"
                / "frozen_main_empirical_validation_20260730"
                / "candidate_agreement.csv",
                WORK_DIR
                / "runs"
                / "frozen_main_empirical_test_20260730"
                / "candidate_agreement.csv",
                WORK_DIR
                / "runs"
                / "nominal_validation_top2_corrected_ranks0_64_20260730"
                / "nominal_vjp_oracle.csv",
            ]
        )
        before = {path: _sha(path) for path in watched}
        result = enrichment.enrich(
            WORK_DIR,
            assembled_run=run_dir,
            dry_run=True,
        )
        after = {path: _sha(path) for path in watched}

        self.assertEqual(before, after)
        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(result["certificate_tables_updated"], [])
        self.assertTrue(result["protected_tables_unchanged"])
        self.assertFalse(result["raw_tensor_or_logit_payloads_opened"])
        self.assertEqual(
            result["updated_table_rows"]["margin_deciles"], 280
        )
        self.assertEqual(
            result["updated_table_rows"]["confidence_intervals"], 142
        )


if __name__ == "__main__":
    unittest.main()

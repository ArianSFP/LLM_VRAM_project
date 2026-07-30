from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from rankbounds_nvme.screening_plots import (
    PLOT_FAMILIES,
    ScreeningPlotError,
    generate_screening_plots,
    main,
)


CONFIG = {
    "run_id": "SYNTHETIC_TEST_ONLY",
    "model_sha256": "synthetic-not-a-model",
    "trace_manifest_sha256": "synthetic-not-a-trace",
    "split": "validation",
    "evidence_grade": "synthetic_test_fixture",
    "codec": "high2_centered",
    "basis_method": "activation_pca",
    "coefficient_precision": "16",
    "target_dtype": "float32",
}


def _write_csv(
    path: Path,
    rows: list[dict[str, object]],
    *,
    extra_header: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fields = list(rows[0])
    elif extra_header is not None:
        fields = extra_header
    else:
        raise AssertionError("a header is required")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _row(**values: object) -> dict[str, object]:
    return {**CONFIG, **values}


class ScreeningPlotTests(unittest.TestCase):
    def _fixture(self, root: Path) -> Path:
        run = root / "synthetic_run"
        tables = run / "tables"
        _write_csv(
            tables / "row_sealing_by_rank.csv",
            [
                _row(
                    rank=rank,
                    prompt_domain="SYNTHETIC_TEST_FIXTURE",
                    layer=0,
                    expert=1,
                    projection=projection,
                    selector="flat",
                    rows_evaluated=512,
                    rows_sealed=sealed,
                    rows_unresolved=512 - sealed,
                    unresolved_fraction=1.0 - sealed / 512,
                )
                for rank, sealed in ((0, 0), (8, 128), (16, 256))
                for projection in ("gate", "up")
            ],
        )
        _write_csv(
            tables / "complete_vector_sealing.csv",
            [
                _row(
                    rank=rank,
                    prompt_domain="SYNTHETIC_TEST_FIXTURE",
                    layer=0,
                    projection="gate",
                    occurrences=4,
                    complete_vector_seal_fraction=fraction,
                )
                for rank, fraction in ((0, 0.0), (8, 0.25), (16, 0.5))
            ],
        )
        _write_csv(
            tables / "traffic_pareto.csv",
            [
                _row(
                    rank=rank,
                    prompt_domain="SYNTHETIC_TEST_FIXTURE",
                    projection="all_routed_projections",
                    occurrences=24,
                    sealed_fraction=fraction,
                    total_repair_bytes=total,
                    pareto_optimal=True,
                )
                for rank, fraction, total in (
                    (0, 0.0, 1_000_000),
                    (8, 0.25, 850_000),
                    (16, 0.5, 700_000),
                )
            ],
        )
        return run

    def _all_families_fixture(self, root: Path) -> Path:
        run = self._fixture(root)
        tables = run / "tables"
        _write_csv(
            tables / "gate_up_joint_sealing.csv",
            [
                _row(
                    rank=rank,
                    prompt_domain="SYNTHETIC_TEST_FIXTURE",
                    layer=0,
                    occurrences=4,
                    both_complete_fraction=fraction,
                )
                for rank, fraction in ((0, 0.0), (8, 0.5))
            ],
        )
        _write_csv(
            tables / "down_expert_sealing.csv",
            [
                _row(
                    rank=rank,
                    prompt_domain="SYNTHETIC_TEST_FIXTURE",
                    layer=0,
                    expert=1,
                    occurrences=4,
                    complete_vector_fraction=fraction,
                )
                for rank, fraction in ((0, 0.0), (8, 0.25))
            ],
        )
        _write_csv(
            tables / "down_aggregate_sealing.csv",
            [
                _row(
                    rank=rank,
                    prompt_domain="SYNTHETIC_TEST_FIXTURE",
                    layer=0,
                    occurrences=4,
                    aggregate_complete_fraction=fraction,
                )
                for rank, fraction in ((0, 0.25), (8, 0.75))
            ],
        )
        _write_csv(
            tables / "first_seal_waterfall.csv",
            [
                _row(
                    rank=16,
                    prompt_domain="SYNTHETIC_TEST_FIXTURE",
                    layer=0,
                    projection="gate",
                    first_seal_rank=first_rank,
                    rows=count,
                )
                for first_rank, count in ((0, 10), (8, 20), (16, 30))
            ],
        )
        _write_csv(
            tables / "fallback_rows_per_occurrence.csv",
            [
                _row(rank=16, fallback_rows=value)
                for value in (0, 2, 4, 7, 10)
            ],
        )
        _write_csv(
            tables / "fallback_bytes_per_token.csv",
            [
                _row(rank=16, fallback_bytes_per_token=value)
                for value in (0, 4096, 8192, 16384)
            ],
        )
        _write_csv(
            tables / "layer_rank_requirements.csv",
            [
                _row(
                    rank=16,
                    prompt_domain="SYNTHETIC_TEST_FIXTURE",
                    layer=layer,
                    projection="gate",
                    rows_evaluated=512,
                    rank_for_90_percent=8 if layer == 0 else 16,
                    rank_for_99_percent=16,
                    rank_for_99_9_percent=">max_rank",
                )
                for layer in (0, 1)
            ],
        )
        _write_csv(
            tables / "hard_layers.csv",
            [
                _row(
                    rank=16,
                    projection="gate",
                    layer=layer,
                    occurrences=4,
                    fallback_bytes=value,
                )
                for layer, value in ((0, 80_000), (1, 20_000))
            ],
        )
        _write_csv(
            tables / "hard_experts.csv",
            [
                _row(
                    rank=16,
                    projection="gate",
                    expert=expert,
                    occurrences=4,
                    difficulty_rank=difficulty,
                    cumulative_fallback_fraction=fraction,
                )
                for expert, difficulty, fraction in (
                    (7, 1, 0.8),
                    (11, 2, 1.0),
                )
            ],
        )
        _write_csv(
            tables / "error_budget.csv",
            [
                _row(
                    rank=rank,
                    prompt_domain="SYNTHETIC_TEST_FIXTURE",
                    layer=0,
                    projection="gate",
                    rows=512,
                    coefficient_error_mean=0.01,
                    residual_tail_mean=tail,
                    arithmetic_error_mean=0.001,
                    backend_error_mean=0.0,
                )
                for rank, tail in ((0, 1.0), (8, 0.5))
            ],
        )
        _write_csv(
            tables / "codec_comparison.csv",
            [
                {
                    **_row(
                        rank=16,
                        prompt_domain="SYNTHETIC_TEST_FIXTURE",
                        projection="gate",
                        occurrences=4,
                        total_repair_bytes=total,
                        complete_residual_bytes=1_000_000,
                    ),
                    "codec": codec,
                }
                for codec, total in (
                    ("high2_centered", 700_000),
                    ("four_level_exact_residual", 800_000),
                )
            ],
        )
        _write_csv(
            tables / "basis_comparison.csv",
            [
                {
                    **_row(
                        rank=16,
                        prompt_domain="SYNTHETIC_TEST_FIXTURE",
                        projection="gate",
                        occurrences=4,
                        total_repair_bytes=total,
                        complete_residual_bytes=1_000_000,
                    ),
                    "basis_method": basis,
                }
                for basis, total in (
                    ("activation_pca", 700_000),
                    ("random_control", 950_000),
                )
            ],
        )
        _write_csv(
            tables / "precision_comparison.csv",
            [
                {
                    **_row(
                        rank=16,
                        prompt_domain="SYNTHETIC_TEST_FIXTURE",
                        projection="gate",
                        occurrences=4,
                        total_repair_bytes=total,
                    ),
                    "coefficient_precision": precision,
                }
                for precision, total in (("16", 700_000), ("64", 900_000))
            ],
        )
        _write_csv(
            tables / "routing_weight_strata.csv",
            [
                _row(
                    rank=16,
                    projection="down",
                    routing_weight_decile=decile,
                    occurrences=4,
                    unresolved_fraction=value,
                )
                for decile, value in (("decile_1", 0.8), ("decile_10", 0.2))
            ],
        )
        _write_csv(
            tables / "activation_norm_strata.csv",
            [
                _row(
                    rank=16,
                    projection="gate",
                    activation_norm_decile=decile,
                    occurrences=4,
                    unresolved_fraction=value,
                )
                for decile, value in (("decile_1", 0.2), ("decile_10", 0.9))
            ],
        )
        _write_csv(
            tables / "nvme_io.csv",
            [
                _row(
                    rank=16,
                    stage="SYNTHETIC_TEST_FIXTURE",
                    sequence_id="synthetic_sequence",
                    token_position=position,
                    observed_read_bytes=read_bytes,
                    elapsed_seconds=seconds,
                )
                for position, read_bytes, seconds in (
                    (0, 1_000_000, 2.0),
                    (1, 1_200_000, 2.2),
                )
            ],
        )
        _write_csv(
            tables / "ideal_vs_deployable.csv",
            [
                _row(
                    rank=rank,
                    sequence_id="synthetic_sequence",
                    token_position=0,
                    layer=0,
                    expert=1,
                    projection="gate",
                    deployable_total_repair_bytes=deployable,
                    ideal_total_repair_bytes=ideal,
                )
                for rank, ideal, deployable in (
                    (0, 900_000, 1_000_000),
                    (8, 650_000, 850_000),
                    (16, 500_000, 700_000),
                )
            ],
        )
        _write_csv(
            tables / "seal_deficit_by_rank.csv",
            [
                _row(
                    rank=rank,
                    bound_grade="ideal_geometry",
                    metadata_grade="exact_float64_research_control",
                    layer=0,
                    projection="gate",
                    rows_unresolved=unresolved,
                    endpoint_deficit_local_ulps_p50=p50,
                    endpoint_deficit_local_ulps_p90=p90,
                    endpoint_deficit_local_ulps_p99=p99,
                )
                for rank, unresolved, p50, p90, p99 in (
                    (0, 512, 256.0, 1024.0, 4096.0),
                    (8, 384, 8.0, 64.0, 512.0),
                    (16, 128, 0.0, 2.0, 32.0),
                )
            ],
        )
        return run

    def test_registry_covers_all_requested_families(self) -> None:
        self.assertEqual(len(PLOT_FAMILIES), 22)
        self.assertEqual(len(PLOT_FAMILIES), len(set(PLOT_FAMILIES)))

    def test_generates_labelled_svg_and_honest_availability(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run = self._fixture(Path(raw))
            summary = generate_screening_plots(
                run,
                filters={"split": "validation"},
            )
            self.assertGreaterEqual(summary["plots_created"], 5)
            availability_path = Path(summary["availability_csv"])
            with availability_path.open(newline="", encoding="utf-8") as stream:
                availability = list(csv.DictReader(stream))
            self.assertEqual(
                {row["family"] for row in availability},
                set(PLOT_FAMILIES),
            )
            self.assertTrue(
                any(
                    row["family"] == "fallback_row_histogram"
                    and row["status"] == "unavailable"
                    and "raw" in row["reason"]
                    for row in availability
                )
            )
            first_svg = Path(summary["output_dir"]) / summary["plot_files"][0]
            text = first_svg.read_text(encoding="utf-8")
            for fragment in (
                "split=validation",
                "evidence_grade=synthetic_test_fixture",
                "codec=high2_centered",
                "basis=activation_pca",
                "coefficient_precision=16",
                "target_dtype=float32",
                "sample_count=",
            ):
                self.assertIn(fragment, text)
            self.assertIn("<title", text)
            self.assertIn("<desc", text)

    def test_header_only_table_never_creates_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            run = root / "synthetic_run"
            header = [
                *CONFIG,
                "rank",
                "projection",
                "rows_evaluated",
                "unresolved_fraction",
            ]
            _write_csv(
                run / "tables" / "row_sealing_by_rank.csv",
                [],
                extra_header=header,
            )
            summary = generate_screening_plots(run)
            self.assertEqual(summary["plots_created"], 0)
            self.assertEqual(
                set(summary["families_unavailable"]), set(PLOT_FAMILIES)
            )
            self.assertEqual(
                list(Path(summary["output_dir"]).glob("*.svg")),
                [],
            )

    def test_outputs_are_deterministic_and_conflicts_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run = self._fixture(Path(raw))
            first = generate_screening_plots(run)
            second = generate_screening_plots(run)
            self.assertEqual(first["plot_files"], second["plot_files"])
            plot = Path(first["output_dir"]) / first["plot_files"][0]
            plot.write_text("conflicting content", encoding="utf-8")
            with self.assertRaisesRegex(
                ScreeningPlotError, "immutable output"
            ):
                generate_screening_plots(run)
            self.assertFalse(
                any(
                    path.name.endswith(".tmp")
                    for path in Path(first["output_dir"]).iterdir()
                )
            )

    def test_module_cli_entry_function(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run = self._fixture(Path(raw))
            output = Path(raw) / "synthetic_cli_plots"
            code = main(
                [
                    "--run-dir",
                    str(run),
                    "--output-dir",
                    str(output),
                    "--split",
                    "validation",
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue((output / "plot_availability.csv").is_file())

    def test_every_renderer_is_exercised_with_synthetic_test_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run = self._all_families_fixture(Path(raw))
            summary = generate_screening_plots(run)
            self.assertEqual(summary["families_unavailable"], ())
            self.assertEqual(
                set(summary["families_available"]),
                set(PLOT_FAMILIES),
            )
            self.assertGreaterEqual(summary["plots_created"], len(PLOT_FAMILIES))
            for filename in summary["plot_files"]:
                path = Path(summary["output_dir"]) / filename
                text = path.read_text(encoding="utf-8")
                self.assertTrue(text.startswith('<?xml version="1.0"'))
                self.assertTrue(text.rstrip().endswith("</svg>"))
                ET.fromstring(text)

    def test_lossless_ideal_pairing_and_seal_deficit_sources_are_used(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run = self._all_families_fixture(Path(raw))
            summary = generate_screening_plots(run)
            availability_path = Path(summary["availability_csv"])
            with availability_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            by_family: dict[str, list[dict[str, str]]] = {}
            for row in rows:
                by_family.setdefault(row["family"], []).append(row)

            ideal_rows = by_family[
                "ideal_geometry_vs_deployable_metadata"
            ]
            self.assertTrue(
                all(
                    row["source_tables"] == "ideal_vs_deployable.csv"
                    for row in ideal_rows
                )
            )
            deficit_rows = by_family["seal_deficit_vs_rank"]
            self.assertTrue(
                all(
                    row["source_tables"] == "seal_deficit_by_rank.csv"
                    for row in deficit_rows
                )
            )
            deficit_svg = (
                Path(summary["output_dir"]) / deficit_rows[0]["svg_path"]
            ).read_text(encoding="utf-8")
            self.assertIn("log10(1+x) scale", deficit_svg)
            self.assertIn(
                "&quot;y_scale&quot;: &quot;log1p10&quot;",
                deficit_svg,
            )

    def test_seal_deficit_accepts_required_radius_schema(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run = self._fixture(Path(raw))
            _write_csv(
                run / "tables" / "seal_deficit_by_rank.csv",
                [
                    _row(
                        rank=rank,
                        bound_grade="mathematical_sound",
                        metadata_grade="deployable_metadata",
                        layer=3,
                        projection="up",
                        unresolved_rows=unresolved,
                        required_radius_reduction_ulps_p50=p50,
                        required_radius_reduction_ulps_p90=p90,
                        required_radius_reduction_ulps_p99=p99,
                    )
                    for rank, unresolved, p50, p90, p99 in (
                        (0, 512, 64.0, 512.0, 4096.0),
                        (8, 128, 1.0, 8.0, 64.0),
                    )
                ],
            )
            summary = generate_screening_plots(run)
            self.assertIn(
                "seal_deficit_vs_rank",
                summary["families_available"],
            )
            availability_path = Path(summary["availability_csv"])
            with availability_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            deficit = next(
                row for row in rows if row["family"] == "seal_deficit_vs_rank"
            )
            svg = (
                Path(summary["output_dir"]) / deficit["svg_path"]
            ).read_text(encoding="utf-8")
            self.assertIn("metric=required_radius_reduction_ulps", svg)


if __name__ == "__main__":
    unittest.main()

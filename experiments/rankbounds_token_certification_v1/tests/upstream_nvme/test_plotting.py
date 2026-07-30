from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import pandas as pd

from rankbounds_nvme.plotting import (
    PLOT_FAMILIES,
    PLOT_FUNCTIONS,
    PlotBackendUnavailable,
    PlotInputError,
    build_plot_metadata,
    generate_plot_suite,
    matplotlib_available,
    plot_codec_comparison,
    plot_unresolved_fraction_vs_rank,
)


CONFIG = {
    "split": "test",
    "evidence_grade": "genuine_activation_nvme_screening",
    "codec": "high2_centered",
    "basis_method": "activation_pca",
    "coefficient_precision": "float32",
    "target_dtype": "float32",
}


def configured(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame([{**CONFIG, **row} for row in rows])


class PlotValidationTests(unittest.TestCase):
    def test_all_required_plot_families_are_registered(self) -> None:
        self.assertEqual(set(PLOT_FUNCTIONS), set(PLOT_FAMILIES))
        self.assertEqual(len(PLOT_FAMILIES), 21)

    def test_metadata_contains_full_configuration_and_sample_count(self) -> None:
        frame = configured(
            [
                {"rank": 0, "unresolved_fraction": 1.0, "rows_evaluated": 512},
                {"rank": 8, "unresolved_fraction": 0.5, "rows_evaluated": 512},
            ]
        )
        metadata = build_plot_metadata(
            frame,
            family="unresolved_fraction_vs_rank",
            display_title="Unresolved fraction versus cumulative rank",
        )
        self.assertEqual(metadata.sample_count, 512)
        self.assertEqual(metadata.sample_count_source, "rows_evaluated")
        for key, value in CONFIG.items():
            self.assertEqual(metadata.configuration[key], str(value))
            self.assertIn(f"{key}={value}", metadata.title)
        self.assertIn("sample_count=512", metadata.title)

    def test_header_only_data_is_rejected_without_creating_a_plot(self) -> None:
        columns = [*CONFIG, "rank", "unresolved_fraction"]
        empty = pd.DataFrame(columns=columns)
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "should_not_exist.png"
            with self.assertRaisesRegex(PlotInputError, "header-only"):
                plot_unresolved_fraction_vs_rank(empty, output_path=output)
            self.assertFalse(output.exists())

    def test_mixed_unlabelled_operating_points_are_rejected(self) -> None:
        frame = configured(
            [
                {"rank": 0, "unresolved_fraction": 1.0},
                {"rank": 8, "unresolved_fraction": 0.5},
            ]
        )
        frame.loc[1, "codec"] = "four_level_exact_residual"
        with self.assertRaisesRegex(PlotInputError, "explicit label"):
            plot_unresolved_fraction_vs_rank(frame)

    def test_suite_requires_explicit_data_and_never_fills_missing_families(self) -> None:
        with self.assertRaisesRegex(PlotInputError, "at least one"):
            generate_plot_suite({}, Path("unused"))
        with self.assertRaisesRegex(PlotInputError, "missing explicit data"):
            generate_plot_suite(
                {"unresolved_fraction_vs_rank": {"kwargs": {}}},
                Path("unused"),
            )

    def test_valid_plot_reports_optional_backend_cleanly(self) -> None:
        if matplotlib_available():
            self.skipTest("backend is available; exercised by rendering tests")
        frame = configured(
            [
                {"rank": 0, "unresolved_fraction": 1.0},
                {"rank": 8, "unresolved_fraction": 0.5},
            ]
        )
        with self.assertRaises(PlotBackendUnavailable):
            plot_unresolved_fraction_vs_rank(frame, sample_count=2)


@unittest.skipUnless(matplotlib_available(), "Matplotlib is not installed")
class PlotRenderingTests(unittest.TestCase):
    def tearDown(self) -> None:
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_png_contains_auditable_in_memory_metadata(self) -> None:
        frame = configured(
            [
                {"rank": 0, "unresolved_fraction": 1.0},
                {"rank": 8, "unresolved_fraction": 0.5},
            ]
        )
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "curve.png"
            figure = plot_unresolved_fraction_vs_rank(
                frame, sample_count=2, output_path=output
            )
            self.assertTrue(output.is_file())
            metadata = figure._rankbounds_metadata
            self.assertEqual(metadata["sample_count"], 2)
            self.assertEqual(metadata["configuration"]["split"], "test")
            self.assertIn("evidence_grade=", figure.axes[0].get_title())

    def test_explicit_codec_comparison_labels_mixed_codec(self) -> None:
        frame = configured(
            [
                {
                    "codec": "high2_centered",
                    "rank": 0,
                    "total_repair_bytes": 100,
                },
                {
                    "codec": "high2_centered",
                    "rank": 8,
                    "total_repair_bytes": 60,
                },
                {
                    "codec": "four_level_exact_residual",
                    "rank": 0,
                    "total_repair_bytes": 120,
                },
                {
                    "codec": "four_level_exact_residual",
                    "rank": 8,
                    "total_repair_bytes": 70,
                },
            ]
        )
        figure = plot_codec_comparison(frame, sample_count=4)
        labels = [line.get_label() for line in figure.axes[0].lines]
        self.assertTrue(any("codec=high2_centered" in label for label in labels))
        self.assertTrue(
            any("codec=four_level_exact_residual" in label for label in labels)
        )

    def test_suite_generates_only_requested_family(self) -> None:
        frame = configured(
            [
                {"rank": 0, "unresolved_fraction": 1.0},
                {"rank": 8, "unresolved_fraction": 0.5},
            ]
        )
        with tempfile.TemporaryDirectory() as raw:
            generated = generate_plot_suite(
                {
                    "unresolved_fraction_vs_rank": {
                        "data": frame,
                        "kwargs": {"sample_count": 2},
                    }
                },
                raw,
            )
            self.assertEqual(set(generated), {"unresolved_fraction_vs_rank"})
            self.assertTrue(generated["unresolved_fraction_vs_rank"].is_file())
            self.assertEqual(len(list(Path(raw).glob("*.png"))), 1)


if __name__ == "__main__":
    unittest.main()

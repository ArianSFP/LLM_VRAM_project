from __future__ import annotations

import unittest

import numpy as np

from rankbounds_nvme.bounds import assert_orthonormal
from rankbounds_nvme.training import (
    CompactPreview,
    CompactPreviewSelector,
    OracleSelector,
    PathChoice,
    ProjectionOnlySelector,
    branch_occupancy,
    deterministic_sequence_split,
    fit_initial_tree,
    selector_regret,
    train_compact_previews,
    train_fixed_bases,
    train_flat_codebook,
)


class SequenceSplitTests(unittest.TestCase):
    def test_split_is_deterministic_70_15_15_and_has_no_leakage(self) -> None:
        sequence_ids = np.repeat(
            np.asarray([f"sequence-{index:03d}" for index in range(100)]),
            3,
        )
        first = deterministic_sequence_split(sequence_ids, seed=71)
        second = deterministic_sequence_split(sequence_ids[::-1], seed=71)

        self.assertEqual(len(first.train_sequences), 70)
        self.assertEqual(len(first.validation_sequences), 15)
        self.assertEqual(len(first.test_sequences), 15)
        self.assertEqual(first.train.size, 210)
        self.assertEqual(first.validation.size, 45)
        self.assertEqual(first.test.size, 45)
        self.assertEqual(
            set(first.train_sequences), set(second.train_sequences)
        )
        self.assertEqual(
            set(first.validation_sequences),
            set(second.validation_sequences),
        )
        self.assertEqual(
            set(first.test_sequences), set(second.test_sequences)
        )

        split_sequences = [
            set(sequence_ids[indices])
            for indices in (first.train, first.validation, first.test)
        ]
        self.assertTrue(split_sequences[0].isdisjoint(split_sequences[1]))
        self.assertTrue(split_sequences[0].isdisjoint(split_sequences[2]))
        self.assertTrue(split_sequences[1].isdisjoint(split_sequences[2]))

    def test_small_split_reserves_both_held_out_sets(self) -> None:
        split = deterministic_sequence_split(
            np.asarray(["a", "b", "c", "d"]), seed=3
        )
        self.assertEqual(
            tuple(map(len, split.sequence_dict().values())), (2, 1, 1)
        )
        train, validation, test = split
        self.assertEqual(train.size + validation.size + test.size, 4)


class BasisTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(101)
        self.activations = rng.normal(size=(64, 20))
        self.residuals = rng.normal(size=(4, 12, 20))

    def test_fixed_basis_wrappers_are_exact_rank_and_deterministic(self) -> None:
        first = train_fixed_bases(self.activations, self.residuals, 4)
        second = train_fixed_bases(self.activations, self.residuals, 4)
        self.assertEqual(
            set(first), {"activation_pca", "residual_svd", "joint_greedy"}
        )
        for name, basis in first.items():
            self.assertEqual(basis.shape, (20, 4))
            assert_orthonormal(basis)
            np.testing.assert_allclose(basis, second[name], atol=1e-12)

    def test_flat_codebook_has_individually_orthonormal_bases(self) -> None:
        codebook = train_flat_codebook(
            self.activations,
            4,
            codebook_size=4,
            seed=9,
            max_iterations=8,
        )
        codebook.validate()
        self.assertEqual(len(codebook.bases), 4)
        self.assertEqual(codebook.assignments.shape, (64,))
        self.assertEqual(set(codebook.assignments.tolist()), {0, 1, 2, 3})
        for basis in codebook.bases:
            self.assertEqual(basis.shape, (20, 4))
            assert_orthonormal(basis)

        repeated = train_flat_codebook(
            self.activations,
            4,
            codebook_size=4,
            seed=9,
            max_iterations=8,
        )
        np.testing.assert_array_equal(
            codebook.assignments, repeated.assignments
        )
        for left, right in zip(codebook.bases, repeated.bases):
            np.testing.assert_allclose(left, right, atol=1e-12)

    def test_initial_tree_has_four_four_eight_path_geometry(self) -> None:
        trained = fit_initial_tree(
            self.activations,
            seed=17,
            max_iterations=5,
        )
        trained.validate()
        paths = trained.paths()
        self.assertEqual(len(paths), 1 + 4 + 8)
        leaf_paths = {
            name: bands
            for name, bands in paths.items()
            if name.count("/") == 2
        }
        self.assertEqual(len(leaf_paths), 8)
        for bands in leaf_paths.values():
            self.assertEqual([band.shape[1] for band in bands], [4, 4, 8])
            cumulative = np.concatenate(bands, axis=1)
            self.assertEqual(cumulative.shape, (20, 16))
            assert_orthonormal(cumulative)
        self.assertEqual(trained.branch_assignments.shape, (64,))
        self.assertEqual(trained.leaf_assignments.shape, (64,))

        repeated = fit_initial_tree(
            self.activations,
            seed=17,
            max_iterations=5,
        )
        np.testing.assert_array_equal(
            trained.branch_assignments, repeated.branch_assignments
        )
        np.testing.assert_array_equal(
            trained.leaf_assignments, repeated.leaf_assignments
        )
        for path, bands in paths.items():
            for left, right in zip(bands, repeated.paths()[path]):
                np.testing.assert_allclose(left, right, atol=1e-11)


class SelectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.paths = {
            "root/branch0/leaf0": np.eye(4, dtype=np.float64)[:, :2],
            "root/branch1/leaf0": np.eye(4, dtype=np.float64)[:, 2:],
        }
        self.activation = np.asarray([3.0, 2.0, 0.1, 0.0])

    def test_oracle_and_projection_select_paths_but_cannot_seal(self) -> None:
        oracle = OracleSelector().choose(
            self.activation,
            self.paths,
            costs={
                "root/branch0/leaf0": 12.0,
                "root/branch1/leaf0": 3.0,
            },
        )
        projection = ProjectionOnlySelector().choose(
            self.activation, self.paths
        )
        self.assertEqual(oracle.path, "root/branch1/leaf0")
        self.assertEqual(projection.path, "root/branch0/leaf0")
        for choice in (oracle, projection):
            self.assertIsInstance(choice, PathChoice)
            self.assertFalse(hasattr(choice, "sealed"))
            self.assertFalse(hasattr(choice, "seal"))

    def test_compact_preview_training_and_selector_interface(self) -> None:
        rng = np.random.default_rng(21)
        activations = rng.normal(size=(40, 4))
        costs = {
            "root/branch0/leaf0": 5.0
            + 2.0 * np.linalg.norm(activations[:, :2], axis=1),
            "root/branch1/leaf0": 5.0
            + 2.0 * np.linalg.norm(activations[:, 2:], axis=1),
        }
        previews = train_compact_previews(
            activations, costs, tile_count=2
        )
        selector = CompactPreviewSelector(previews)
        selected = selector.choose(self.activation, self.paths)
        expected = min(
            previews,
            key=lambda path: (previews[path].predict(self.activation), path),
        )
        self.assertEqual(selected.path, expected)
        self.assertFalse(hasattr(selected, "sealed"))

        manual = CompactPreviewSelector(
            {
                "a": CompactPreview((0, 2, 4), np.asarray([1.0, 0.0])),
                "b": CompactPreview((0, 2, 4), np.asarray([0.0, 1.0])),
            }
        )
        self.assertEqual(
            manual.select_path(np.asarray([0.1, 0.1, 3.0, 4.0])), "a"
        )

    def test_branch_occupancy_and_selector_regret(self) -> None:
        choices = ["a", "a", "b", "c"]
        occupancy = branch_occupancy(
            choices,
            sequence_ids=["s0", "s0", "s1", "s2"],
            all_paths=["a", "b", "c", "d"],
        )
        by_path = {entry.path: entry for entry in occupancy}
        self.assertEqual(by_path["a"].occurrences, 2)
        self.assertEqual(by_path["a"].unique_sequences, 1)
        self.assertEqual(by_path["d"].occurrences, 0)
        self.assertAlmostEqual(
            sum(entry.occupancy_fraction for entry in occupancy), 1.0
        )

        costs = {
            "a": np.asarray([1.0, 9.0, 4.0]),
            "b": np.asarray([3.0, 2.0, 5.0]),
            "c": np.asarray([6.0, 4.0, 1.0]),
        }
        fallback = {
            "a": np.asarray([1.0, 8.0, 3.0]),
            "b": np.asarray([2.0, 1.0, 4.0]),
            "c": np.asarray([5.0, 3.0, 0.0]),
        }
        summary = selector_regret(
            ["a", "a", "b"],
            costs,
            fallback_rows=fallback,
            selector="projection_only",
        )
        self.assertEqual(summary.decisions, 3)
        self.assertAlmostEqual(summary.exact_path_match_fraction, 1.0 / 3.0)
        self.assertEqual(summary.oracle_bytes, 4.0)
        self.assertEqual(summary.selected_bytes, 15.0)
        self.assertAlmostEqual(summary.byte_regret_fraction, 11.0 / 4.0)
        self.assertEqual(summary.extra_fallback_rows, 11.0)


if __name__ == "__main__":
    unittest.main()

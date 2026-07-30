from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from rankbounds_nvme.bounds import assert_orthonormal
from rankbounds_nvme.streaming_basis import (
    StreamingGram,
    deterministic_random_orthonormal,
    joint_greedy_from_grams,
    write_basis_checkpoint,
)


class StreamingBasisTests(unittest.TestCase):
    def test_chunked_gram_matches_dense_and_resumes_by_merge(self):
        rng = np.random.default_rng(7)
        rows = rng.normal(size=(31, 9))
        left = StreamingGram.create(9)
        left.update(rows[:11])
        right = StreamingGram.create(9)
        right.update(rows[11:20])
        right.update(rows[20:])
        left.merge(right)
        np.testing.assert_allclose(left.gram, rows.T @ rows, rtol=1e-14, atol=1e-14)
        self.assertEqual(left.rows, 31)
        basis = left.principal_basis(5)
        assert_orthonormal(basis)

    def test_random_and_joint_bases_are_deterministic(self):
        random_a = deterministic_random_orthonormal(12, 6, seed=42)
        random_b = deterministic_random_orthonormal(12, 6, seed=42)
        np.testing.assert_array_equal(random_a, random_b)
        rng = np.random.default_rng(99)
        activation = StreamingGram.create(12)
        activation.update(rng.normal(size=(20, 12)))
        residual = StreamingGram.create(12)
        residual.update(rng.normal(size=(30, 12)))
        joint_a = joint_greedy_from_grams(activation, residual, 4)
        joint_b = joint_greedy_from_grams(activation, residual, 4)
        np.testing.assert_allclose(joint_a, joint_b)
        assert_orthonormal(joint_a)

    def test_thin_factor_pca_and_deterministic_completion(self):
        rng = np.random.default_rng(123)
        rows = rng.normal(size=(7, 31))
        gram = StreamingGram.create(31)
        gram.update(rows[:3])
        gram.update(rows[3:])
        basis = gram.principal_basis(12)
        assert_orthonormal(basis)
        # The leading seven-dimensional subspace must contain every retained
        # source row; directions beyond the sample rank are a deterministic
        # orthonormal completion and carry no training energy.
        projected = rows @ basis[:, :7] @ basis[:, :7].T
        np.testing.assert_allclose(projected, rows, rtol=1e-11, atol=1e-11)
        np.testing.assert_array_equal(basis, gram.principal_basis(12))

    def test_checkpoint_round_trip_and_provenance(self):
        basis = deterministic_random_orthonormal(7, 3, seed=5)
        with tempfile.TemporaryDirectory() as raw:
            checkpoint = write_basis_checkpoint(
                Path(raw),
                basis,
                method="random_orthonormal",
                layer=2,
                projection="gate",
                training_sequences=["train-b", "train-a"],
                seed=5,
                approximation="deterministic_control",
                source_hashes=["b", "a"],
            )
            loaded = np.load(checkpoint.basis_path, allow_pickle=False)
            np.testing.assert_array_equal(loaded, basis)
            self.assertTrue(checkpoint.metadata_path.is_file())


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

import numpy as np

from rankbounds_nvme.bases import (
    activation_pca,
    build_initial_tree,
    joint_greedy_basis,
    residual_svd,
)
from rankbounds_nvme.bounds import assert_orthonormal, orthonormalize


class BasisTests(unittest.TestCase):
    def test_fixed_bases_are_orthonormal(self) -> None:
        rng = np.random.default_rng(2)
        activations = rng.normal(size=(32, 16))
        residuals = rng.normal(size=(3, 8, 16))
        for basis in (
            activation_pca(activations, 4),
            residual_svd(residuals, 4),
            joint_greedy_basis(activations, residuals, 4),
        ):
            assert_orthonormal(basis)

    def test_initial_tree_has_path_ranks_4_8_16(self) -> None:
        rng = np.random.default_rng(3)
        root = orthonormalize(rng.normal(size=(32, 4)))
        branches = []
        leaves = []
        for _ in range(4):
            branch = orthonormalize(
                rng.normal(size=(32, 4)), against=root
            )
            branches.append(branch)
            prefix = np.concatenate((root, branch), axis=1)
            leaves.append(
                [
                    orthonormalize(
                        rng.normal(size=(32, 8)), against=prefix
                    )
                    for _ in range(2)
                ]
            )
        tree = build_initial_tree(root, branches, leaves)
        tree.validate()
        ranks = sorted({sum(band.shape[1] for band in path) for path in tree.paths().values()})
        self.assertEqual(ranks, [4, 8, 16])


if __name__ == "__main__":
    unittest.main()


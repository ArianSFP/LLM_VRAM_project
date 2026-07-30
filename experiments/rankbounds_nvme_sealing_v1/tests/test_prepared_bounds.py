from __future__ import annotations

import unittest

import numpy as np

from rankbounds_nvme.bounds import (
    evaluate_rank_bound,
    exact_residual_row_fallback,
)
from rankbounds_nvme.prepared_bounds import (
    GridPoint,
    evaluate_prepared_grid,
    exact_residual_row_fallback_prepared,
    prepare_projection_grid,
)
from rankbounds_nvme.rounding import same_target_bits, target_dtype


class PreparedBoundTests(unittest.TestCase):
    def setUp(self) -> None:
        generator = np.random.default_rng(20260729)
        self.rows = 7
        self.width = 8
        first, _ = np.linalg.qr(
            generator.normal(size=(self.width, 4))
        )
        second, _ = np.linalg.qr(
            generator.normal(size=(self.width, 4))
        )
        self.bases = {
            "activation_pca": first,
            "random_control": second,
        }
        self.w0 = generator.normal(
            scale=0.125, size=(self.rows, self.width)
        )
        # A component in the first prepared span plus a smaller component
        # outside it gives both easy and unresolved controlled rows.
        coefficients = generator.normal(
            scale=0.04, size=(self.rows, 4)
        )
        outside = generator.normal(
            scale=0.002, size=(self.rows, self.width)
        )
        self.residual = coefficients @ first.T + outside
        # Exact zero-residual control rows guarantee that the test exercises
        # successful sealing as well as fallback behavior.
        self.residual[:2] = 0.0
        self.ranks = (0, 1, 2, 4)
        self.precisions = (64, 16)

    def test_norm_identity_rho_contains_exact_tail_without_tail_matrix(
        self,
    ) -> None:
        prepared = prepare_projection_grid(
            self.w0,
            self.residual,
            self.bases,
            ranks=self.ranks,
            coefficient_precisions=self.precisions,
        )
        self.assertEqual(
            prepared.coefficient_product_count, len(self.bases)
        )
        self.assertEqual(prepared.represented_tail_matrix_count, 0)

        for name, method in prepared.methods.items():
            previous_rho = None
            for rank in self.ranks:
                basis = method.basis_max[:, :rank]
                exact_tail = self.residual - (
                    self.residual @ basis
                ) @ basis.T
                exact_norm = np.linalg.norm(exact_tail, axis=1)
                rho = method.ranks[rank].rho
                self.assertTrue(
                    np.all(exact_norm <= np.nextafter(rho, np.inf)),
                    (name, rank, exact_norm, rho),
                )
                if previous_rho is not None:
                    self.assertTrue(np.all(rho <= previous_rho))
                previous_rho = rho

    def test_grid_contains_reference_and_agrees_with_reference_fallback(
        self,
    ) -> None:
        prepared = prepare_projection_grid(
            self.w0,
            self.residual,
            self.bases,
            ranks=self.ranks,
            coefficient_precisions=self.precisions,
        )
        coefficient_object = prepared.methods[
            "activation_pca"
        ].coefficients_max
        total_prepared_seals = 0
        total_reference_seals = 0

        for seed, target in ((7, "float32"), (11, "float16")):
            activation = np.random.default_rng(seed).normal(
                scale=0.5, size=self.width
            )
            cached = prepared.prepare_activation(
                activation,
                target=target,
            )
            # Group coefficients are shared by every activation preparation.
            self.assertIs(
                coefficient_object,
                cached.projection.methods[
                    "activation_pca"
                ].coefficients_max,
            )
            reference = self.w0 @ activation + self.residual @ activation
            reference_rounded = np.asarray(
                reference, dtype=target_dtype(target)
            )

            for method_name, method in prepared.methods.items():
                previous_tail = {
                    precision: None for precision in self.precisions
                }
                for rank in self.ranks:
                    for precision in self.precisions:
                        point = GridPoint(
                            method_name, rank, precision
                        )
                        result = cached.evaluate(
                            method_name, rank, precision
                        )
                        self.assertIs(
                            result,
                            cached.evaluate(
                                method_name, rank, precision
                            ),
                        )
                        self.assertEqual(
                            result.cumulative_rank, rank
                        )
                        self.assertEqual(
                            result.coefficient_precision, precision
                        )
                        if previous_tail[precision] is not None:
                            self.assertTrue(
                                np.all(
                                    result.tail_error
                                    <= previous_tail[precision]
                                ),
                                point,
                            )
                        previous_tail[precision] = result.tail_error
                        self.assertIs(result.y0, cached.y0)
                        self.assertTrue(
                            np.all(reference >= result.seal.lower),
                            point,
                        )
                        self.assertTrue(
                            np.all(reference <= result.seal.upper),
                            point,
                        )
                        if np.any(result.seal.sealed):
                            self.assertTrue(
                                np.all(
                                    same_target_bits(
                                        result.seal.rounded[
                                            result.seal.sealed
                                        ],
                                        reference_rounded[
                                            result.seal.sealed
                                        ],
                                        target,
                                    )
                                ),
                                point,
                            )

                        legacy = evaluate_rank_bound(
                            self.w0,
                            self.residual,
                            activation,
                            method.basis_max[:, :rank],
                            precision,
                            target=target,
                        )
                        self.assertTrue(
                            np.all(reference >= legacy.seal.lower),
                            point,
                        )
                        self.assertTrue(
                            np.all(reference <= legacy.seal.upper),
                            point,
                        )
                        jointly_sealed = (
                            result.seal.sealed
                            & legacy.seal.sealed
                        )
                        if np.any(jointly_sealed):
                            self.assertTrue(
                                np.all(
                                    same_target_bits(
                                        result.seal.rounded[
                                            jointly_sealed
                                        ],
                                        legacy.seal.rounded[
                                            jointly_sealed
                                        ],
                                        target,
                                    )
                                ),
                                point,
                            )
                        prepared_fallback = (
                            exact_residual_row_fallback_prepared(
                                cached, result
                            )
                        )
                        legacy_fallback = exact_residual_row_fallback(
                            self.w0,
                            self.residual,
                            activation,
                            legacy,
                            target=target,
                        )
                        self.assertTrue(
                            np.all(
                                same_target_bits(
                                    prepared_fallback,
                                    legacy_fallback,
                                    target,
                                )
                            ),
                            point,
                        )
                        self.assertTrue(
                            np.all(
                                same_target_bits(
                                    prepared_fallback,
                                    reference_rounded,
                                    target,
                                )
                            ),
                            point,
                        )
                        total_prepared_seals += int(
                            np.count_nonzero(result.seal.sealed)
                        )
                        total_reference_seals += int(
                            np.count_nonzero(legacy.seal.sealed)
                        )

            all_results = evaluate_prepared_grid(cached)
            self.assertEqual(
                len(all_results),
                len(self.bases)
                * len(self.ranks)
                * len(self.precisions),
            )
            # Rank zero has no method dependence and shares the heavy result.
            self.assertIs(
                cached.evaluate("activation_pca", 0, 64),
                cached.evaluate("random_control", 0, 64),
            )

        self.assertGreater(total_prepared_seals, 0)
        self.assertGreater(total_reference_seals, 0)

    def test_inputs_are_owned_and_invalid_membership_is_rejected(self) -> None:
        w0 = self.w0.copy()
        residual = self.residual.copy()
        bases = {
            name: value.copy() for name, value in self.bases.items()
        }
        prepared = prepare_projection_grid(
            w0,
            residual,
            bases,
            ranks=self.ranks,
            coefficient_precisions=self.precisions,
        )
        original_hash = prepared.residual_sha256
        w0.fill(99)
        residual.fill(99)
        for value in bases.values():
            value.fill(99)
        self.assertEqual(prepared.residual_sha256, original_hash)
        activation = prepared.prepare_activation(np.ones(self.width))
        with self.assertRaises(KeyError):
            activation.evaluate("missing", 1, 64)
        with self.assertRaises(KeyError):
            activation.evaluate("activation_pca", 3, 64)
        with self.assertRaises(KeyError):
            activation.evaluate("activation_pca", 1, 8)

    def test_randomized_containment_and_fallback_stress(self) -> None:
        for seed in range(10):
            generator = np.random.default_rng(seed)
            rows, width = 5, 6
            basis, _ = np.linalg.qr(
                generator.normal(size=(width, 4))
            )
            w0 = generator.normal(scale=0.2, size=(rows, width))
            residual = generator.normal(
                scale=0.03, size=(rows, width)
            )
            activation = generator.normal(scale=0.4, size=width)
            prepared = prepare_projection_grid(
                w0,
                residual,
                {"controlled": basis},
                ranks=self.ranks,
                coefficient_precisions=self.precisions,
            )
            cached = prepared.prepare_activation(
                activation, target="float32"
            )
            reference = w0 @ activation + residual @ activation
            for rank in self.ranks:
                for precision in self.precisions:
                    result = cached.evaluate(
                        "controlled", rank, precision
                    )
                    self.assertTrue(
                        np.all(reference >= result.seal.lower),
                        (seed, rank, precision),
                    )
                    self.assertTrue(
                        np.all(reference <= result.seal.upper),
                        (seed, rank, precision),
                    )
                    legacy = evaluate_rank_bound(
                        w0,
                        residual,
                        activation,
                        basis[:, :rank],
                        precision,
                        target="float32",
                    )
                    prepared_output = (
                        exact_residual_row_fallback_prepared(
                            cached, result
                        )
                    )
                    legacy_output = exact_residual_row_fallback(
                        w0,
                        residual,
                        activation,
                        legacy,
                        target="float32",
                    )
                    self.assertTrue(
                        np.all(
                            same_target_bits(
                                prepared_output,
                                legacy_output,
                                "float32",
                            )
                        ),
                        (seed, rank, precision),
                    )


if __name__ == "__main__":
    unittest.main()

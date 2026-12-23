import numpy as np
import pytest

from fedsimsup.aggregation import (
    compute_alpha,
    compute_beta,
    compute_lambda,
    mix_with_similarity,
    weighted_average,
)


def test_paper_coefficients():
    assert compute_lambda(10, 5, 2) == pytest.approx(0.5)
    assert compute_beta(1, 1000, 40, 3 / 7) == pytest.approx(1.0)
    assert compute_alpha(1, 1000, 10, 5, 2) == pytest.approx(0.5)
    assert compute_beta(1000, 1000, 40, 3 / 7) < 1.0


def test_weighted_average_and_similarity_mix_do_not_mutate_inputs():
    first = {"w": np.array([0.0, 2.0])}
    second = {"w": np.array([2.0, 0.0])}
    averaged = weighted_average([first, second], [1, 3])
    np.testing.assert_allclose(averaged["w"], [1.5, 0.5])
    current = {"w": np.array([1.0, 1.0])}
    mixed = mix_with_similarity(current, [first, second], [1.0, 0.0], 0.25)
    np.testing.assert_allclose(mixed["w"], [0.75, 1.25])
    np.testing.assert_allclose(current["w"], [1.0, 1.0])

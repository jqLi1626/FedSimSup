import numpy as np

from fedsimsup.similarity import cosine_similarity_matrix, label_distribution


def test_label_distribution_is_normalized():
    distribution = label_distribution([0, 0, 2], 4)
    np.testing.assert_allclose(distribution, [2 / 3, 0, 1 / 3, 0])


def test_cosine_similarity_handles_zero_vectors():
    matrix = cosine_similarity_matrix([[1, 0], [1, 0], [0, 0]])
    np.testing.assert_allclose(matrix, [[1, 1, 0], [1, 1, 0], [0, 0, 1]])

import numpy as np
import pytest

from jobai_match.features.similarity import (
    cosine_similarity,
)


def test_identical_vectors():
    x = np.array([1, 2, 3])

    assert cosine_similarity(x, x) == pytest.approx(1.0)


def test_orthogonal_vectors():
    x = np.array([1, 0])
    y = np.array([0, 1])

    assert cosine_similarity(x, y) == pytest.approx(0.0)


def test_opposite_vectors():
    x = np.array([1, 2])
    y = np.array([-1, -2])

    assert cosine_similarity(x, y) == pytest.approx(-1.0)


def test_known_similarity():
    x = np.array([1, 2, 3])
    y = np.array([2, 1, 3])

    assert cosine_similarity(x, y) == pytest.approx(13 / 14)


def test_zero_vector():
    x = np.array([0, 0])
    y = np.array([1, 2])

    with pytest.raises(ValueError):
        cosine_similarity(x, y)


def test_different_shapes():
    x = np.array([1, 2])
    y = np.array([1, 2, 3])

    with pytest.raises(ValueError):
        cosine_similarity(x, y)

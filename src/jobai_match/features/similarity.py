import numpy as np


def cosine_similarity(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Expected 1D vectors")

    if x.shape != y.shape:
        raise ValueError("Vector shapes must match")

    norm_x = np.linalg.norm(x)
    norm_y = np.linalg.norm(y)

    if norm_x == 0 or norm_y == 0:
        raise ValueError("Zero vector is not allowed")

    similarity = np.dot(x, y) / (norm_x * norm_y)

    return float(np.clip(similarity, -1.0, 1.0))

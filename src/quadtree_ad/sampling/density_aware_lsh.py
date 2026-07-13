from typing import Optional

import numpy as np


class DensityAwareLSHSampler:
    def __init__(
        self,
        num_tables: int = 6,
        num_rff: int = 64,
        sigma: float = 1.0,
        random_state: Optional[int] = None,
    ) -> None:
        self.num_tables = num_tables
        self.num_rff = num_rff
        self.sigma = max(sigma, 1e-6)
        self.rng = np.random.default_rng(random_state)

    def density(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2:
            raise ValueError("Expected a 2D feature matrix.")
        if len(features) == 0:
            return np.zeros((0,), dtype=np.float32)

        centered = features - features.mean(axis=0, keepdims=True)
        num_points, dim = centered.shape
        densities = np.zeros(num_points, dtype=np.float32)
        scale = 1.0 / self.sigma

        for _ in range(self.num_tables):
            projection = self.rng.normal(0.0, scale, size=(dim, self.num_rff)).astype(np.float32)
            bias = self.rng.uniform(0.0, 2.0 * np.pi, size=(self.num_rff,)).astype(np.float32)
            mapped = np.cos(centered @ projection + bias)
            codes = (mapped >= 0).astype(np.uint8)
            packed = np.packbits(codes, axis=1)
            _, inverse, counts = np.unique(packed, axis=0, return_inverse=True, return_counts=True)
            densities += counts[inverse].astype(np.float32)

        return densities / float(self.num_tables)

    def sample_indices(self, features: np.ndarray, sample_size: int) -> np.ndarray:
        num_points = len(features)
        if sample_size >= num_points:
            return np.arange(num_points, dtype=np.int64)
        if sample_size <= 0:
            raise ValueError("sample_size must be positive.")
        densities = self.density(features)
        weights = 1.0 / np.maximum(densities, 1.0)
        weights /= weights.sum()
        indices = self.rng.choice(num_points, size=sample_size, replace=False, p=weights)
        return np.sort(indices.astype(np.int64))

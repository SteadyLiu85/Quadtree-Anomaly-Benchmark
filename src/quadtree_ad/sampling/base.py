from typing import Protocol

import numpy as np


class FeatureSampler(Protocol):
    def sample_indices(self, features: np.ndarray, sample_size: int) -> np.ndarray:
        ...

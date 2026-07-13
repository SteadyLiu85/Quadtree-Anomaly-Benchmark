from dataclasses import dataclass
from typing import Dict

import numpy as np


class RunningStats:
    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, values: np.ndarray) -> None:
        flat = np.asarray(values, dtype=np.float64).reshape(-1)
        for value in flat:
            self.count += 1
            delta = value - self.mean
            self.mean += delta / self.count
            delta2 = value - self.mean
            self.m2 += delta * delta2

    def finalize(self, std_factor: float) -> "LayerScoreStats":
        if self.count <= 1:
            std = 0.0
        else:
            std = float(np.sqrt(self.m2 / (self.count - 1)))
        threshold = max(float(self.mean + std_factor * std), 1e-6)
        return LayerScoreStats(mean=float(self.mean), std=std, threshold=threshold, split_threshold=threshold, count=self.count)


@dataclass
class LayerScoreStats:
    mean: float
    std: float
    threshold: float
    split_threshold: float
    count: int

    def normalize(self, score_map: np.ndarray) -> np.ndarray:
        return score_map / max(self.threshold, 1e-6)

    def to_state(self) -> Dict:
        return {
            "mean": self.mean,
            "std": self.std,
            "threshold": self.threshold,
            "split_threshold": self.split_threshold,
            "count": self.count,
        }

    @classmethod
    def from_state(cls, payload: Dict) -> "LayerScoreStats":
        return cls(
            mean=float(payload["mean"]),
            std=float(payload["std"]),
            threshold=float(payload["threshold"]),
            split_threshold=float(payload["split_threshold"]),
            count=int(payload["count"]),
        )

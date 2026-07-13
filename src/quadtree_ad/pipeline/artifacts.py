from dataclasses import dataclass
from typing import Dict

import numpy as np

from quadtree_ad.memory.bank import MemoryRepository
from quadtree_ad.scoring.statistics import LayerScoreStats


@dataclass
class TrainingArtifacts:
    memory_repository: MemoryRepository
    layer_stats: Dict[str, LayerScoreStats]

    def to_state(self) -> Dict:
        return {
            "memory_repository": self.memory_repository.to_state(),
            "layer_stats": {name: stats.to_state() for name, stats in self.layer_stats.items()},
        }

    @classmethod
    def from_state(cls, payload: Dict) -> "TrainingArtifacts":
        return cls(
            memory_repository=MemoryRepository.from_state(payload["memory_repository"]),
            layer_stats={name: LayerScoreStats.from_state(item) for name, item in payload["layer_stats"].items()},
        )

    def summary(self) -> Dict:
        return {
            "memory_bank_sizes": self.memory_repository.bank_sizes(),
            "layer_stats": {name: stats.to_state() for name, stats in self.layer_stats.items()},
        }


@dataclass
class PredictionResult:
    heatmap: np.ndarray
    image_score: float
    raw_maps: Dict[str, np.ndarray]
    normalized_maps: Dict[str, np.ndarray]
    adjusted_maps: Dict[str, np.ndarray]

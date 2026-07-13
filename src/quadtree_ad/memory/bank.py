from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass
class LayerMemoryBank:
    name: str
    features: np.ndarray

    def to_state(self) -> Dict:
        return {"name": self.name, "features": self.features}

    @classmethod
    def from_state(cls, payload: Dict) -> "LayerMemoryBank":
        return cls(name=payload["name"], features=np.asarray(payload["features"], dtype=np.float32))


class MemoryRepository:
    def __init__(self, layer_banks: List[LayerMemoryBank], knn_k: int = 1, metric: str = "euclidean") -> None:
        self.layer_banks = {bank.name: bank for bank in layer_banks}
        self.knn_k = knn_k
        self.metric = metric
        self.indexes = {}
        self._build_indexes()

    def _build_indexes(self) -> None:
        self.indexes = {}
        for name, bank in self.layer_banks.items():
            index = NearestNeighbors(
                n_neighbors=min(self.knn_k, len(bank.features)),
                metric=self.metric,
                algorithm="auto",
            )
            index.fit(bank.features)
            self.indexes[name] = index

    def query(self, layer_name: str, features: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
        if len(features) == 0:
            return np.zeros((0,), dtype=np.float32)
        index = self.indexes[layer_name]
        distances = []
        for start in range(0, len(features), chunk_size):
            chunk = features[start : start + chunk_size]
            dist, _ = index.kneighbors(chunk, return_distance=True)
            distances.append(dist.mean(axis=1).astype(np.float32))
        return np.concatenate(distances, axis=0)

    def bank_sizes(self) -> Dict[str, int]:
        return {name: int(len(bank.features)) for name, bank in self.layer_banks.items()}

    def to_state(self) -> Dict:
        return {
            "knn_k": self.knn_k,
            "metric": self.metric,
            "layer_banks": [bank.to_state() for bank in self.layer_banks.values()],
        }

    @classmethod
    def from_state(cls, payload: Dict) -> "MemoryRepository":
        banks = [LayerMemoryBank.from_state(item) for item in payload["layer_banks"]]
        return cls(layer_banks=banks, knn_k=payload["knn_k"], metric=payload["metric"])

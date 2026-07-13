from typing import Dict, List

import numpy as np

from quadtree_ad.utils.image import upsample_map


class SoftGateFusion:
    def __init__(self, layer_order: List[str], alpha: float, beta: float, strength: float) -> None:
        self.layer_order = list(layer_order)
        self.alpha = alpha
        self.beta = beta
        self.strength = strength

    def apply(self, normalized_maps: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        adjusted = {}
        top = self.layer_order[-1]
        adjusted[top] = normalized_maps[top]
        for index in range(len(self.layer_order) - 2, -1, -1):
            child = self.layer_order[index]
            parent = self.layer_order[index + 1]
            parent_up = upsample_map(adjusted[parent], normalized_maps[child].shape, mode="nearest")
            gate = 1.0 / (1.0 + np.exp(-self.alpha * (parent_up - self.beta)))
            multiplier = 1.0 + self.strength * (2.0 * gate - 1.0)
            adjusted[child] = normalized_maps[child] * multiplier.astype(np.float32)
        return adjusted

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List

import torch

from quadtree_ad.hierarchy.topology import LayerGeometry, QuadtreeTopology


@dataclass
class FeatureLayer:
    name: str
    tensor: torch.Tensor

    @property
    def channels(self) -> int:
        return int(self.tensor.shape[1])

    @property
    def spatial_shape(self) -> List[int]:
        return [int(self.tensor.shape[-2]), int(self.tensor.shape[-1])]

    def flatten_batch(self) -> torch.Tensor:
        batch, channels, _, _ = self.tensor.shape
        return self.tensor.permute(0, 2, 3, 1).reshape(batch, -1, channels)

    def flatten_single(self, batch_index: int) -> torch.Tensor:
        return self.flatten_batch()[batch_index]


class FeaturePyramid:
    def __init__(self, layers: "OrderedDict[str, FeatureLayer]") -> None:
        self.layers = layers
        geometry = [
            LayerGeometry(
                name=layer.name,
                channels=layer.channels,
                height=layer.spatial_shape[0],
                width=layer.spatial_shape[1],
            )
            for layer in layers.values()
        ]
        self.topology = QuadtreeTopology(geometry)

    @classmethod
    def from_tensor_dict(cls, payload: Dict[str, torch.Tensor]) -> "FeaturePyramid":
        ordered = OrderedDict()
        for name, tensor in payload.items():
            ordered[name] = FeatureLayer(name=name, tensor=tensor)
        return cls(ordered)

    @property
    def layer_names(self) -> List[str]:
        return list(self.layers.keys())

    @property
    def batch_size(self) -> int:
        first = next(iter(self.layers.values()))
        return int(first.tensor.shape[0])

    def __getitem__(self, layer_name: str) -> FeatureLayer:
        return self.layers[layer_name]

    def items(self) -> Iterable:
        return self.layers.items()

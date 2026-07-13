from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class LayerGeometry:
    name: str
    channels: int
    height: int
    width: int


class QuadtreeTopology:
    def __init__(self, layers: List[LayerGeometry]) -> None:
        if not layers:
            raise ValueError("Topology requires at least one layer.")
        self.layers = layers
        self._validate()

    def _validate(self) -> None:
        for index in range(len(self.layers) - 1):
            current = self.layers[index]
            parent = self.layers[index + 1]
            if parent.height > current.height or parent.width > current.width:
                raise ValueError("Layer order must progress from fine to coarse resolution.")

    @property
    def layer_names(self) -> List[str]:
        return [layer.name for layer in self.layers]

    def top_down_names(self) -> List[str]:
        return list(reversed(self.layer_names))

    def bottom_up_names(self) -> List[str]:
        return list(self.layer_names)

    def parent_of(self, layer_name: str) -> Optional[str]:
        names = self.layer_names
        index = names.index(layer_name)
        if index == len(names) - 1:
            return None
        return names[index + 1]

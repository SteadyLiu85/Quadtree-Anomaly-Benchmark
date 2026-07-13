from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    Wide_ResNet50_2_Weights,
    resnet18,
    resnet34,
    resnet50,
    wide_resnet50_2,
)
from torchvision.models.feature_extraction import create_feature_extractor

from .pyramid import FeaturePyramid


BACKBONES = {
    "resnet18": (resnet18, ResNet18_Weights.DEFAULT),
    "resnet34": (resnet34, ResNet34_Weights.DEFAULT),
    "resnet50": (resnet50, ResNet50_Weights.DEFAULT),
    "wide_resnet50_2": (wide_resnet50_2, Wide_ResNet50_2_Weights.DEFAULT),
}


class FeaturePyramidExtractor(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        feature_layers: List[str],
        pretrained: bool = True,
        add_root_layer: bool = True,
        root_max_size: int = 8,
        root_name: str = "root",
    ) -> None:
        super().__init__()
        if backbone_name not in BACKBONES:
            raise ValueError("Unsupported backbone: %s" % backbone_name)

        factory, default_weights = BACKBONES[backbone_name]
        weights = default_weights if pretrained else None
        backbone = factory(weights=weights)
        self.extractor = create_feature_extractor(backbone, return_nodes={name: name for name in feature_layers})
        self.backbone_name = backbone_name
        self.feature_layers = list(feature_layers)
        self.add_root_layer = add_root_layer
        self.root_max_size = root_max_size
        self.root_name = root_name

    @property
    def output_layers(self) -> List[str]:
        names = list(self.feature_layers)
        if self.add_root_layer:
            names.append(self.root_name)
        return names

    def forward(self, images: torch.Tensor) -> FeaturePyramid:
        features = self.extractor(images)
        ordered: Dict[str, torch.Tensor] = {name: features[name] for name in self.feature_layers}
        if self.add_root_layer:
            root = ordered[self.feature_layers[-1]]
            while root.shape[-2] > self.root_max_size or root.shape[-1] > self.root_max_size:
                root = F.max_pool2d(root, kernel_size=2, stride=2)
            ordered[self.root_name] = root
        return FeaturePyramid.from_tensor_dict(ordered)

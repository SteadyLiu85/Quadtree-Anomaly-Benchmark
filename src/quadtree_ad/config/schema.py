from dataclasses import dataclass, field
from typing import Dict, List, Optional

from quadtree_ad.utils.io import load_yaml


@dataclass
class ExperimentConfig:
    name: str = "quadtree_ad"
    output_dir: str = "outputs/quadtree_ad"
    seed: int = 42
    device: Optional[str] = None


@dataclass
class DataConfig:
    root: str = ""
    source_type: str = "auto"
    category: str = ""
    manifest_path: str = ""
    split_name: str = "1cls.csv"
    image_column: str = "image"
    mask_column: str = "mask"
    label_column: str = "label"
    split_column: str = "split"
    category_column: str = "object"
    train_split: str = "train"
    eval_split: str = "test"
    train_label_mode: str = "normal_only"
    normal_labels: List[str] = field(default_factory=lambda: ["normal", "good"])
    image_size: int = 512
    batch_size: int = 4
    eval_batch_size: int = 1
    num_workers: int = 0


@dataclass
class BackboneConfig:
    name: str = "resnet50"
    pretrained: bool = True
    feature_layers: List[str] = field(default_factory=lambda: ["layer2", "layer3", "layer4"])
    add_root_layer: bool = True
    root_max_size: int = 8
    root_name: str = "root"


@dataclass
class SamplingConfig:
    type: str = "density_aware_lsh"
    num_tables: int = 6
    num_rff: int = 64
    sigma: float = 1.0
    candidate_budget_per_image: Dict[str, int] = field(default_factory=dict)
    bank_size_per_layer: Dict[str, int] = field(default_factory=dict)
    stats_budget_per_batch: Dict[str, int] = field(default_factory=dict)


@dataclass
class MemoryConfig:
    knn_k: int = 1
    metric: str = "euclidean"
    query_chunk_size: int = 8192


@dataclass
class InferenceConfig:
    gate_alpha: float = 8.0
    gate_beta: float = 1.0
    gate_strength: float = 0.75
    image_score_percentile: float = 99.5
    std_factor: float = 3.0
    use_pruning: bool = False


@dataclass
class RootConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    @classmethod
    def from_dict(cls, payload: Dict) -> "RootConfig":
        return cls(
            experiment=ExperimentConfig(**payload.get("experiment", {})),
            data=DataConfig(**payload.get("data", {})),
            backbone=BackboneConfig(**payload.get("backbone", {})),
            sampling=SamplingConfig(**payload.get("sampling", {})),
            memory=MemoryConfig(**payload.get("memory", {})),
            inference=InferenceConfig(**payload.get("inference", {})),
        )


def load_config(path: str) -> RootConfig:
    return RootConfig.from_dict(load_yaml(path))

from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

from quadtree_ad.config.schema import DataConfig

from .records import DatasetIndex
from .sources import build_dataset_index
from .transforms import build_image_transform, build_mask_transform


IMG_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTENSIONS


class TrainingImageDataset(Dataset):
    def __init__(self, records, image_size: int) -> None:
        self.records = list(records)
        self.transform = build_image_transform(image_size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record.image_path).convert("RGB")
        return {
            "image": self.transform(image),
            "path": str(record.image_path),
            "label": torch.tensor(record.label_id, dtype=torch.long),
            "label_name": record.label_name,
            "category": record.category,
            "split": record.split,
        }


class EvaluationImageDataset(Dataset):
    def __init__(self, records, image_size: int) -> None:
        self.records = list(records)
        self.image_transform = build_image_transform(image_size)
        self.mask_transform = build_mask_transform(image_size)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record.image_path).convert("RGB")
        image_tensor = self.image_transform(image)
        if record.mask_path is not None:
            mask = Image.open(record.mask_path).convert("L")
            mask_tensor = (self.mask_transform(mask) > 0.0).float()
        else:
            mask_tensor = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(record.label_id, dtype=torch.long),
            "label_name": record.label_name,
            "defect_type": record.defect_type,
            "category": record.category,
            "path": str(record.image_path),
            "split": record.split,
        }


class FolderImageDataset(Dataset):
    def __init__(self, input_path: str, image_size: int) -> None:
        input_root = Path(input_path)
        if input_root.is_file():
            paths = [input_root]
        else:
            paths = sorted(path for path in input_root.rglob("*") if _is_image(path))
        if not paths:
            raise FileNotFoundError("No images found in %s" % input_path)
        self.paths = paths
        self.transform = build_image_transform(image_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        image = Image.open(path).convert("RGB")
        return {"image": self.transform(image), "path": str(path)}


def select_train_index(index: DatasetIndex, config: DataConfig) -> DatasetIndex:
    label_mode = config.train_label_mode or "normal_only"
    has_split = any(record.split for record in index.records)
    split = config.train_split if (config.train_split and has_split) else None
    return index.filter(category=config.category or None, split=split, label_mode=label_mode)


def select_eval_index(index: DatasetIndex, config: DataConfig) -> DatasetIndex:
    has_split = any(record.split for record in index.records)
    split = config.eval_split if (config.eval_split and has_split) else None
    return index.filter(category=config.category or None, split=split)


def build_train_dataset(config: DataConfig, dataset_index: Optional[DatasetIndex] = None) -> TrainingImageDataset:
    dataset_index = dataset_index or build_dataset_index(config)
    selected = select_train_index(dataset_index, config)
    return TrainingImageDataset(selected.records, image_size=config.image_size)


def build_eval_dataset(config: DataConfig, dataset_index: Optional[DatasetIndex] = None) -> EvaluationImageDataset:
    dataset_index = dataset_index or build_dataset_index(config)
    selected = select_eval_index(dataset_index, config)
    return EvaluationImageDataset(selected.records, image_size=config.image_size)

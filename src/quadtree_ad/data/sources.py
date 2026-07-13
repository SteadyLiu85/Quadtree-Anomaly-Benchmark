import csv
from pathlib import Path
from typing import List, Optional

from quadtree_ad.config.schema import DataConfig

from .records import DatasetIndex, SampleRecord


IMG_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


def _normalize_normal_labels(normal_labels: List[str]) -> set:
    return {label.strip().lower() for label in normal_labels}


def _detect_source_type(config: DataConfig) -> str:
    if config.source_type != "auto":
        return config.source_type
    root = Path(config.root)
    if config.manifest_path:
        return "manifest_csv"
    if (root / "split_csv").exists():
        return "manifest_csv"
    if any((path / "train").exists() and (path / "test").exists() for path in root.iterdir() if path.is_dir()):
        return "mvtec_dir"
    if config.category and (root / config.category / "train").exists() and (root / config.category / "test").exists():
        return "mvtec_dir"
    if any(path.suffix.lower() in IMG_EXTENSIONS for path in root.iterdir() if path.is_file()):
        return "image_folder"
    raise ValueError("Unable to infer data source type from root: %s" % root)


def build_dataset_index(config: DataConfig) -> DatasetIndex:
    source_type = _detect_source_type(config)
    if source_type == "mvtec_dir":
        return _build_mvtec_index(config)
    if source_type == "manifest_csv":
        return _build_manifest_index(config)
    if source_type == "image_folder":
        return _build_image_folder_index(config)
    raise ValueError("Unsupported data source type: %s" % source_type)


def _build_mvtec_index(config: DataConfig) -> DatasetIndex:
    root = Path(config.root)
    if config.category:
        categories = [config.category]
    else:
        categories = sorted(
            [
                path.name
                for path in root.iterdir()
                if path.is_dir() and (path / "train").exists() and (path / "test").exists()
            ]
        )
    records: List[SampleRecord] = []
    for category in categories:
        base = root / category
        train_good = base / "train" / "good"
        test_root = base / "test"
        mask_root = base / "ground_truth"
        if train_good.exists():
            for image_path in sorted(path for path in train_good.rglob("*") if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS):
                records.append(
                    SampleRecord(
                        image_path=image_path,
                        label_name="good",
                        label_id=0,
                        split="train",
                        category=category,
                        defect_type="normal",
                    )
                )
        if test_root.exists():
            for defect_dir in sorted([path for path in test_root.iterdir() if path.is_dir()]):
                is_normal = defect_dir.name == "good"
                for image_path in sorted(path for path in defect_dir.iterdir() if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS):
                    mask_path = None
                    if not is_normal:
                        candidate = mask_root / defect_dir.name / ("%s_mask.png" % image_path.stem)
                        if candidate.exists():
                            mask_path = candidate
                    records.append(
                        SampleRecord(
                            image_path=image_path,
                            label_name="good" if is_normal else defect_dir.name,
                            label_id=0 if is_normal else 1,
                            split="test",
                            category=category,
                            defect_type="normal" if is_normal else defect_dir.name,
                            mask_path=mask_path,
                        )
                    )
    return DatasetIndex(records=records, source_type="mvtec_dir", root=root)


def _build_manifest_index(config: DataConfig) -> DatasetIndex:
    root = Path(config.root)
    manifest_path = _resolve_path(root, config.manifest_path) if config.manifest_path else root / "split_csv" / config.split_name
    if not manifest_path.exists():
        raise FileNotFoundError("Manifest file not found: %s" % manifest_path)

    normal_labels = _normalize_normal_labels(config.normal_labels)
    records: List[SampleRecord] = []
    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            category = (row.get(config.category_column) or config.category or "").strip()
            if config.category and category and category != config.category:
                continue
            image_value = (row.get(config.image_column) or "").strip()
            if not image_value:
                continue
            label_name = (row.get(config.label_column) or "").strip()
            label_id = 0 if label_name.lower() in normal_labels else 1
            mask_value = (row.get(config.mask_column) or "").strip()
            split = (row.get(config.split_column) or "").strip()
            mask_path = _resolve_path(root, mask_value) if mask_value else None
            records.append(
                SampleRecord(
                    image_path=_resolve_path(root, image_value),
                    label_name=label_name,
                    label_id=label_id,
                    split=split,
                    category=category or config.category,
                    defect_type="normal" if label_id == 0 else label_name,
                    mask_path=mask_path,
                    metadata={key: value for key, value in row.items() if value is not None},
                )
            )
    return DatasetIndex(records=records, source_type="manifest_csv", root=root)


def _build_image_folder_index(config: DataConfig) -> DatasetIndex:
    root = Path(config.root)
    records = []
    for image_path in sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS):
        records.append(
            SampleRecord(
                image_path=image_path,
                label_name="unknown",
                label_id=0,
                split="",
                category=config.category or "",
                defect_type="unknown",
            )
        )
    return DatasetIndex(records=records, source_type="image_folder", root=root)

import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from quadtree_ad.api import QuadtreeAnomalyModel
from quadtree_ad.config.schema import RootConfig
from quadtree_ad.data import build_dataset_index, build_eval_dataset, build_train_dataset
from quadtree_ad.metrics import compute_image_metrics, compute_pixel_metrics
from quadtree_ad.utils import ensure_dir, save_overlay, set_seed


def _make_base_image(size: int, rng: np.random.Generator) -> Image.Image:
    image = Image.new("RGB", (size, size), color=(225, 225, 225))
    draw = ImageDraw.Draw(image)
    x0 = int(rng.integers(size // 6, size // 3))
    y0 = int(rng.integers(size // 6, size // 3))
    x1 = int(rng.integers(size * 2 // 3, size * 5 // 6))
    y1 = int(rng.integers(size * 2 // 3, size * 5 // 6))
    color = int(rng.integers(130, 175))
    draw.rounded_rectangle((x0, y0, x1, y1), radius=size // 14, fill=(color, color, color))
    for _ in range(8):
        px = int(rng.integers(0, size))
        py = int(rng.integers(0, size))
        radius = int(rng.integers(1, 3))
        shade = int(rng.integers(200, 240))
        draw.ellipse((px, py, px + radius, py + radius), fill=(shade, shade, shade))
    return image


def _inject_anomaly(image: Image.Image, size: int, rng: np.random.Generator):
    image = image.copy()
    mask = Image.new("L", (size, size), color=0)
    draw_image = ImageDraw.Draw(image)
    draw_mask = ImageDraw.Draw(mask)
    x0 = int(rng.integers(size // 3, size * 2 // 3))
    y0 = int(rng.integers(size // 3, size * 2 // 3))
    x1 = min(size - 1, x0 + int(rng.integers(size // 10, size // 6)))
    y1 = min(size - 1, y0 + int(rng.integers(size // 18, size // 10)))
    draw_image.rectangle((x0, y0, x1, y1), fill=(20, 20, 20))
    draw_mask.rectangle((x0, y0, x1, y1), fill=255)
    return image, mask


def build_synthetic_mvtec(root: Path, category: str = "toy", size: int = 128) -> Path:
    if root.exists():
        shutil.rmtree(root)
    train_dir = root / category / "train" / "good"
    test_good_dir = root / category / "test" / "good"
    test_bad_dir = root / category / "test" / "scratch"
    mask_dir = root / category / "ground_truth" / "scratch"
    for directory in [train_dir, test_good_dir, test_bad_dir, mask_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    for index in range(10):
        _make_base_image(size, rng).save(train_dir / ("%03d.png" % index))
    for index in range(4):
        _make_base_image(size, rng).save(test_good_dir / ("%03d.png" % index))
    for index in range(4):
        anomaly, mask = _inject_anomaly(_make_base_image(size, rng), size, rng)
        anomaly.save(test_bad_dir / ("%03d.png" % index))
        mask.save(mask_dir / ("%03d_mask.png" % index))
    return root


def make_config() -> RootConfig:
    return RootConfig.from_dict(
        {
            "experiment": {"name": "smoke", "output_dir": "outputs/smoke_run", "seed": 42, "device": "cpu"},
            "data": {"root": "outputs/smoke_dataset", "source_type": "mvtec_dir", "category": "toy", "image_size": 128, "batch_size": 2, "eval_batch_size": 1},
            "backbone": {
                "name": "resnet18",
                "pretrained": False,
                "feature_layers": ["layer2", "layer3", "layer4"],
                "add_root_layer": True,
                "root_max_size": 4,
                "root_name": "root",
            },
            "sampling": {
                "num_tables": 4,
                "num_rff": 32,
                "sigma": 1.0,
                "candidate_budget_per_image": {"layer2": 256, "layer3": 128, "layer4": 64, "root": 32},
                "bank_size_per_layer": {"layer2": 1024, "layer3": 512, "layer4": 256, "root": 128},
                "stats_budget_per_batch": {"layer2": 1024, "layer3": 512, "layer4": 256, "root": 128},
            },
            "memory": {"knn_k": 1, "metric": "euclidean", "query_chunk_size": 4096},
            "inference": {
                "gate_alpha": 6.0,
                "gate_beta": 1.0,
                "gate_strength": 0.5,
                "image_score_percentile": 99.0,
                "std_factor": 3.0,
                "use_pruning": True,
            },
        }
    )


def main() -> None:
    set_seed(42)
    data_root = build_synthetic_mvtec(PROJECT_ROOT / "outputs" / "smoke_dataset")
    output_dir = ensure_dir(str(PROJECT_ROOT / "outputs" / "smoke_run"))
    config = make_config()
    model = QuadtreeAnomalyModel(config)
    dataset_index = build_dataset_index(config.data)

    train_dataset = build_train_dataset(config.data, dataset_index)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=False, num_workers=0)
    model.fit(train_loader)
    model.save(str(output_dir / "model.pt"))

    test_dataset = build_eval_dataset(config.data, dataset_index)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    labels = []
    image_scores = []
    masks = []
    heatmaps = []

    for index, batch in enumerate(test_loader):
        result = model.predict_batch(batch["image"], use_pruning=True)[0]
        labels.append(int(batch["label"].item()))
        image_scores.append(float(result.image_score))
        masks.append(batch["mask"][0].squeeze(0).cpu().numpy().astype(np.uint8))
        heatmaps.append(result.heatmap)
        save_overlay(batch["image"][0], result.heatmap, str(output_dir / ("sample_%02d.png" % index)))

    metrics = {}
    metrics.update(compute_image_metrics(labels, image_scores))
    metrics.update(compute_pixel_metrics(masks, heatmaps))
    print(metrics)


if __name__ == "__main__":
    main()

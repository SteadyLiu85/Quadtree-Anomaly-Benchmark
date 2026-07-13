import argparse
import warnings
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from quadtree_ad.api import QuadtreeAnomalyModel
from quadtree_ad.config import load_config
from quadtree_ad.data import build_dataset_index, build_eval_dataset
from quadtree_ad.metrics import compute_image_metrics, compute_pixel_metrics
from quadtree_ad.utils import dump_json, ensure_dir, save_grayscale_map, save_overlay


def _configure_warnings() -> None:
    warnings.filterwarnings("ignore", message=".*has_cuda.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_cudnn.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_mps.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_mkldnn.*deprecated.*")


def main() -> None:
    _configure_warnings()
    parser = argparse.ArgumentParser(description="Evaluate quadtree anomaly detector.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path.")
    parser.add_argument("--output", default=None, help="Optional override for output directory.")
    parser.add_argument("--save-vis", action="store_true", help="Save heatmaps and overlays.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.output:
        config.experiment.output_dir = args.output
    output_dir = ensure_dir(config.experiment.output_dir)
    vis_dir = ensure_dir(str(Path(output_dir) / "visuals"))

    dataset_index = build_dataset_index(config.data)
    dataset = build_eval_dataset(config.data, dataset_index)
    loader = DataLoader(
        dataset,
        batch_size=config.data.eval_batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
    )

    model = QuadtreeAnomalyModel.load(args.checkpoint, device=config.experiment.device)
    labels = []
    image_scores = []
    masks = []
    heatmaps = []
    total_batches = len(loader)

    for batch_index, batch in enumerate(loader):
        results = model.predict_batch(batch["image"])
        for item_index, result in enumerate(results):
            label = int(batch["label"][item_index].item())
            mask = batch["mask"][item_index].squeeze(0).cpu().numpy().astype(np.uint8)
            labels.append(label)
            image_scores.append(float(result.image_score))
            masks.append(mask)
            heatmaps.append(result.heatmap)

            if args.save_vis:
                stem = Path(batch["path"][item_index]).stem
                defect = batch["defect_type"][item_index]
                overlay_path = Path(vis_dir) / ("%04d_%s_%s_overlay.png" % (batch_index, defect, stem))
                heatmap_path = Path(vis_dir) / ("%04d_%s_%s_heatmap.png" % (batch_index, defect, stem))
                save_overlay(batch["image"][item_index], result.heatmap, str(overlay_path))
                save_grayscale_map(result.heatmap, str(heatmap_path))
        if (batch_index + 1) == total_batches or batch_index == 0 or (batch_index + 1) % 10 == 0:
            print("eval %d/%d" % (batch_index + 1, total_batches), flush=True)

    metrics = {}
    metrics.update(compute_image_metrics(labels, image_scores))
    metrics.update(compute_pixel_metrics(masks, heatmaps, image_labels=labels))
    metrics["num_test_images"] = len(dataset)
    metrics["num_anomaly_images"] = int(np.sum(labels))
    metrics["data_summary"] = dataset_index.summary()
    dump_json(str(Path(output_dir) / "eval_metrics.json"), metrics)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()

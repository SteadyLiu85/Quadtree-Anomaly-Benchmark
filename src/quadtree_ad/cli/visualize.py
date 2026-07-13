import argparse
import csv
import shutil
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from quadtree_ad.api import QuadtreeAnomalyModel
from quadtree_ad.config import load_config
from quadtree_ad.data import build_dataset_index, build_eval_dataset
from quadtree_ad.utils import (
    colormap,
    draw_mask_border,
    ensure_dir,
    overlay_binary_mask,
    stack_panels,
    threshold_score_map,
    upsample_map,
)


def _configure_warnings() -> None:
    warnings.filterwarnings("ignore", message=".*has_cuda.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_cudnn.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_mps.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_mkldnn.*deprecated.*")


def _save_array(image: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(output_path)


def main() -> None:
    _configure_warnings()
    parser = argparse.ArgumentParser(description="Visualize dataset samples and prediction results.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path.")
    parser.add_argument("--output", default=None, help="Optional output directory.")
    parser.add_argument("--max-images", type=int, default=24, help="Maximum number of panels to save.")
    parser.add_argument("--only-anomaly", action="store_true", help="Visualize only anomaly samples.")
    parser.add_argument("--pred-threshold", type=float, default=0.5, help="Threshold on normalized heatmap for binary prediction.")
    parser.add_argument("--panel-size", type=int, default=384, help="Square resize size for panel thumbnails.")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(args.output or Path(config.experiment.output_dir) / "viz_panels")
    output_dir = ensure_dir(str(output_dir))
    panel_dir = Path(output_dir) / "panels"
    asset_dir = Path(output_dir) / "assets"
    for directory in (panel_dir, asset_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)

    dataset_index = build_dataset_index(config.data)
    dataset = build_eval_dataset(config.data, dataset_index)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=config.data.num_workers)
    model = QuadtreeAnomalyModel.load(args.checkpoint, device=config.experiment.device)

    manifest_rows = []
    contact_panels = []
    saved = 0
    total = len(loader)

    for batch_index, batch in enumerate(loader):
        record = dataset.records[batch_index]
        scanned = batch_index + 1
        label = int(batch["label"][0].item())
        if args.only_anomaly and label == 0:
            if scanned == 1 or scanned % 10 == 0 or scanned == total:
                print("visualize scanned %d/%d, saved %d" % (scanned, total, saved), flush=True)
            continue

        result = model.predict_batch(batch["image"])[0]
        raw_image = Image.open(record.image_path).convert("RGB")
        image_uint8 = np.array(raw_image)
        image_height, image_width = image_uint8.shape[:2]

        if record.mask_path is not None:
            gt_mask = np.array(Image.open(record.mask_path).convert("L")) > 0
        else:
            gt_mask = np.zeros((image_height, image_width), dtype=bool)

        heatmap = upsample_map(result.heatmap, (image_height, image_width), mode="bilinear")
        pred_mask = threshold_score_map(heatmap, threshold=args.pred_threshold)
        heat_rgb = (colormap(heatmap) * 255.0).astype(np.uint8)
        gt_overlay = overlay_binary_mask(image_uint8, gt_mask, color=(255, 80, 0), alpha=0.5)
        gt_border = draw_mask_border(gt_overlay, gt_mask, color=(255, 255, 0))
        pred_overlay = overlay_binary_mask(image_uint8, pred_mask, color=(0, 255, 255), alpha=0.4)
        pred_border = draw_mask_border(pred_overlay, pred_mask, color=(255, 255, 255))
        compare_overlay = overlay_binary_mask(gt_border, pred_mask, color=(0, 255, 255), alpha=0.35)
        compare_overlay = draw_mask_border(compare_overlay, pred_mask, color=(0, 255, 255))

        stem = record.image_path.stem
        defect = record.defect_type or str(batch["defect_type"][0])
        prefix = "%04d_%s_%s" % (saved, defect, stem)

        original_path = Path(asset_dir) / ("%s_original.png" % prefix)
        gt_overlay_path = Path(asset_dir) / ("%s_gt_overlay.png" % prefix)
        pred_heat_path = Path(asset_dir) / ("%s_pred_heatmap.png" % prefix)
        pred_overlay_path = Path(asset_dir) / ("%s_pred_overlay.png" % prefix)
        compare_path = Path(asset_dir) / ("%s_compare_overlay.png" % prefix)

        _save_array(image_uint8, original_path)
        _save_array(gt_border, gt_overlay_path)
        _save_array(heat_rgb, pred_heat_path)
        _save_array(pred_border, pred_overlay_path)
        _save_array(compare_overlay, compare_path)

        panel = stack_panels(
            [
                ("Original", image_uint8),
                ("GT Overlay", gt_border),
                ("Pred Heatmap", heat_rgb),
                ("Pred Overlay", pred_border),
                ("GT + Pred", compare_overlay),
            ],
            columns=3,
            panel_size=(args.panel_size, args.panel_size),
        )
        panel_path = Path(panel_dir) / ("%s_panel.png" % prefix)
        panel.save(panel_path)

        manifest_rows.append(
            {
                "panel": str(panel_path),
                "image": batch["path"][0],
                "mask": "" if record.mask_path is None else str(record.mask_path),
                "label": label,
                "defect_type": defect,
                "image_score": "%.6f" % result.image_score,
                "gt_pixels": int(gt_mask.sum()),
                "pred_pixels": int(pred_mask.sum()),
                "width": image_width,
                "height": image_height,
            }
        )
        contact_panels.append(
            (
                "%s | y=%d | score=%.3f" % (prefix, label, result.image_score),
                np.array(panel),
            )
        )
        saved += 1
        if saved == args.max_images:
            break
        if scanned == 1 or scanned % 10 == 0 or scanned == total:
            print("visualize scanned %d/%d, saved %d" % (scanned, total, saved), flush=True)

    manifest_path = Path(output_dir) / "manifest.csv"
    with open(manifest_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()) if manifest_rows else ["panel"])
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(row)

    if contact_panels:
        sheet = stack_panels(contact_panels, columns=2, panel_size=(args.panel_size, args.panel_size))
        sheet.save(Path(output_dir) / "contact_sheet.png")

    print("Saved %d panels to %s" % (saved, output_dir), flush=True)


if __name__ == "__main__":
    main()

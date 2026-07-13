import argparse
import warnings
from pathlib import Path

from torch.utils.data import DataLoader

from quadtree_ad.api import QuadtreeAnomalyModel
from quadtree_ad.config import load_config
from quadtree_ad.data import FolderImageDataset
from quadtree_ad.utils import ensure_dir, save_grayscale_map, save_overlay


def _configure_warnings() -> None:
    warnings.filterwarnings("ignore", message=".*has_cuda.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_cudnn.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_mps.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_mkldnn.*deprecated.*")


def main() -> None:
    _configure_warnings()
    parser = argparse.ArgumentParser(description="Run inference for one image or a folder.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path.")
    parser.add_argument("--input", required=True, help="Input image or folder.")
    parser.add_argument("--output", default=None, help="Output directory for visualizations.")
    parser.add_argument("--use-pruning", action="store_true", help="Enable tree pruning.")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = ensure_dir(args.output or str(Path(config.experiment.output_dir) / "infer"))
    dataset = FolderImageDataset(args.input, image_size=config.data.image_size)
    loader = DataLoader(dataset, batch_size=config.data.eval_batch_size, shuffle=False)
    model = QuadtreeAnomalyModel.load(args.checkpoint, device=config.experiment.device)

    for batch in loader:
        results = model.predict_batch(batch["image"], use_pruning=args.use_pruning)
        for index, result in enumerate(results):
            input_path = Path(batch["path"][index])
            overlay_path = Path(output_dir) / ("%s_overlay.png" % input_path.stem)
            heatmap_path = Path(output_dir) / ("%s_heatmap.png" % input_path.stem)
            save_overlay(batch["image"][index], result.heatmap, str(overlay_path))
            save_grayscale_map(result.heatmap, str(heatmap_path))
            print("%s: image_score=%.6f" % (input_path, result.image_score), flush=True)


if __name__ == "__main__":
    main()

import argparse
import warnings
from pathlib import Path

from torch.utils.data import DataLoader

from quadtree_ad.api import QuadtreeAnomalyModel
from quadtree_ad.config import load_config
from quadtree_ad.data import build_dataset_index, build_train_dataset
from quadtree_ad.utils import dump_json, ensure_dir, set_seed


def _configure_warnings() -> None:
    warnings.filterwarnings("ignore", message=".*has_cuda.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_cudnn.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_mps.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*has_mkldnn.*deprecated.*")


def main() -> None:
    _configure_warnings()
    parser = argparse.ArgumentParser(description="Fit quadtree anomaly detector.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--output", default=None, help="Optional override for output directory.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.output:
        config.experiment.output_dir = args.output
    set_seed(config.experiment.seed)
    output_dir = ensure_dir(config.experiment.output_dir)

    dataset_index = build_dataset_index(config.data)
    dataset = build_train_dataset(config.data, dataset_index)
    loader = DataLoader(
        dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=str(config.experiment.device).startswith("cuda"),
    )

    model = QuadtreeAnomalyModel(config)
    last_phase = {"name": None}

    def progress_callback(phase: str, current: int, total: int) -> None:
        phase_name = {
            "collect_candidates": "train/collect_candidates",
            "estimate_thresholds": "train/estimate_thresholds",
        }.get(phase, phase)
        if last_phase["name"] != phase_name:
            print(phase_name, flush=True)
            last_phase["name"] = phase_name
        if current == total or current == 1 or current % 10 == 0:
            print("  %d/%d" % (current, total), flush=True)

    artifacts = model.fit(loader, progress_callback=progress_callback)
    checkpoint_path = Path(output_dir) / "model.pt"
    model.save(str(checkpoint_path))
    dump_json(
        str(Path(output_dir) / "fit_summary.json"),
        {
            "checkpoint": str(checkpoint_path),
            "train_images": len(dataset),
            "data_summary": dataset_index.summary(),
            "device": model.device,
            **artifacts.summary(),
        },
    )
    print("Saved checkpoint to:", checkpoint_path, flush=True)


if __name__ == "__main__":
    main()

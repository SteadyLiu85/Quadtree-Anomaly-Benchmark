import argparse
import json

from quadtree_ad.config import load_config
from quadtree_ad.data import build_dataset_index, select_eval_index, select_train_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect dataset layout through the generic data index.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_index = build_dataset_index(config.data)
    payload = {
        "all": dataset_index.summary(),
        "train": select_train_index(dataset_index, config.data).summary(),
        "eval": select_eval_index(dataset_index, config.data).summary(),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

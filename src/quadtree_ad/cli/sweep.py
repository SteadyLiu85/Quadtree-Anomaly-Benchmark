import argparse
import csv
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

from quadtree_ad.config import load_config
from quadtree_ad.data import build_dataset_index
from quadtree_ad.utils import dump_yaml, ensure_dir, load_yaml


def _replace_or_append(text: str, base_category: str, suffix: str) -> str:
    if base_category and base_category in text:
        return text.replace(base_category, suffix)
    return "%s_%s" % (text, suffix)


def _derive_templates(base_config_path: Path, base_payload: Dict, base_category: str) -> Dict[str, str]:
    experiment_name = base_payload.get("experiment", {}).get("name", base_config_path.stem)
    output_dir = base_payload.get("experiment", {}).get("output_dir", "outputs/%s" % base_config_path.stem)
    config_name = base_config_path.stem
    return {
        "experiment": _replace_or_append(experiment_name, base_category, "{category}"),
        "output": _replace_or_append(output_dir, base_category, "{category}"),
        "config": _replace_or_append(config_name, base_category, "{category}"),
    }


def _discover_categories(base_config_path: Path) -> List[str]:
    config = load_config(str(base_config_path))
    config.data.category = ""
    index = build_dataset_index(config.data)
    categories = sorted({record.category for record in index.records if record.category})
    if not categories:
        raise ValueError("No categories were discovered from the dataset index.")
    return categories


def _run_command(command: List[str], cwd: Path) -> None:
    print(">", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=str(cwd), check=True)


def _write_summary(summary_path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate per-category configs and run fit/eval sequentially.")
    parser.add_argument("--base-config", required=True, help="Base YAML config used as a template.")
    parser.add_argument("--categories", nargs="*", default=None, help="Categories to run.")
    parser.add_argument("--all-categories", action="store_true", help="Discover categories from the dataset index.")
    parser.add_argument("--generated-config-dir", default="configs/generated", help="Directory for generated configs.")
    parser.add_argument("--summary-path", default=None, help="Optional CSV path for aggregated metrics.")
    parser.add_argument("--python", default=sys.executable, help="Python executable used to launch fit/eval scripts.")
    parser.add_argument("--skip-fit", action="store_true", help="Skip training and only run evaluation.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation.")
    parser.add_argument("--save-vis", action="store_true", help="Save eval heatmaps and overlays.")
    parser.add_argument("--save-panels", action="store_true", help="Run result panel visualization after evaluation.")
    parser.add_argument("--only-anomaly-panels", action="store_true", help="When saving panels, keep anomaly samples only.")
    parser.add_argument("--max-panels", type=int, default=12, help="Maximum number of panel images per category.")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing checkpoint or metrics when present.")
    parser.add_argument("--print-only", action="store_true", help="Generate configs and print commands without executing.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    base_config_path = Path(args.base_config)
    if not base_config_path.is_absolute():
        base_config_path = project_root / base_config_path
    base_config_path = base_config_path.resolve()

    generated_config_dir = Path(args.generated_config_dir)
    if not generated_config_dir.is_absolute():
        generated_config_dir = project_root / generated_config_dir
    generated_config_dir = ensure_dir(str(generated_config_dir))

    base_payload = load_yaml(str(base_config_path))
    base_category = base_payload.get("data", {}).get("category", "")
    templates = _derive_templates(base_config_path, base_payload, base_category)

    categories = list(args.categories or [])
    if args.all_categories:
        discovered = _discover_categories(base_config_path)
        categories = discovered if not categories else [category for category in discovered if category in set(categories)]
    if not categories:
        raise ValueError("No categories selected. Use --categories or --all-categories.")

    summary_path = Path(args.summary_path) if args.summary_path else Path("outputs") / ("%s_sweep_summary.csv" % base_config_path.stem)
    if not summary_path.is_absolute():
        summary_path = project_root / summary_path
    summary_rows: List[Dict[str, str]] = []

    for category in categories:
        config_payload = deepcopy(base_payload)
        config_payload.setdefault("data", {})["category"] = category
        config_payload.setdefault("experiment", {})["name"] = templates["experiment"].format(category=category)
        output_dir = templates["output"].format(category=category)
        config_payload["experiment"]["output_dir"] = output_dir

        generated_name = "%s.yaml" % templates["config"].format(category=category)
        generated_config_path = Path(generated_config_dir) / generated_name
        dump_yaml(str(generated_config_path), config_payload)

        output_dir_path = Path(output_dir)
        if not output_dir_path.is_absolute():
            output_dir_path = project_root / output_dir_path
        checkpoint_path = output_dir_path / "model.pt"
        eval_metrics_path = output_dir_path / "eval_metrics.json"

        print("", flush=True)
        print("=== category: %s ===" % category, flush=True)
        print("config:", generated_config_path, flush=True)
        print("output:", output_dir_path, flush=True)

        if not args.skip_fit:
            fit_command = [args.python, "scripts/run_fit.py", "--config", str(generated_config_path)]
            if args.print_only:
                print(">", subprocess.list2cmdline(fit_command), flush=True)
            elif args.skip_existing and checkpoint_path.exists():
                print("skip fit, checkpoint exists:", checkpoint_path, flush=True)
            else:
                _run_command(fit_command, cwd=project_root)

        if not args.skip_eval:
            eval_command = [
                args.python,
                "scripts/run_eval.py",
                "--config",
                str(generated_config_path),
                "--checkpoint",
                str(checkpoint_path),
            ]
            if args.save_vis:
                eval_command.append("--save-vis")
            if args.print_only:
                print(">", subprocess.list2cmdline(eval_command), flush=True)
            elif args.skip_existing and eval_metrics_path.exists():
                print("skip eval, metrics exist:", eval_metrics_path, flush=True)
            else:
                _run_command(eval_command, cwd=project_root)

            if args.save_panels:
                panel_output_dir = output_dir_path / "viz_panels"
                panel_command = [
                    args.python,
                    "scripts/visualize.py",
                    "--config",
                    str(generated_config_path),
                    "--checkpoint",
                    str(checkpoint_path),
                    "--max-images",
                    str(args.max_panels),
                ]
                if args.only_anomaly_panels:
                    panel_command.append("--only-anomaly")
                if args.print_only:
                    print(">", subprocess.list2cmdline(panel_command), flush=True)
                elif args.skip_existing and panel_output_dir.exists() and any(panel_output_dir.iterdir()):
                    print("skip panels, output exists:", panel_output_dir, flush=True)
                else:
                    _run_command(panel_command, cwd=project_root)

        if eval_metrics_path.exists():
            metrics = load_yaml(str(eval_metrics_path)) if eval_metrics_path.suffix in {".yaml", ".yml"} else None
            if metrics is None:
                with open(eval_metrics_path, "r", encoding="utf-8") as handle:
                    metrics = json.load(handle)
            summary_rows.append(
                {
                    "category": category,
                    "config": str(generated_config_path),
                    "output_dir": str(output_dir_path),
                    "instance_auroc": "%.6f" % metrics.get("instance_auroc", 0.0),
                    "image_auroc": "%.6f" % metrics.get("image_auroc", 0.0),
                    "image_ap": "%.6f" % metrics.get("image_ap", 0.0),
                    "full_pixel_auroc": "%.6f" % metrics.get("full_pixel_auroc", 0.0),
                    "full_pixel_ap": "%.6f" % metrics.get("full_pixel_ap", 0.0),
                    "anomaly_pixel_auroc": "%.6f" % metrics.get("anomaly_pixel_auroc", 0.0),
                    "anomaly_pixel_ap": "%.6f" % metrics.get("anomaly_pixel_ap", 0.0),
                    "pixel_auroc": "%.6f" % metrics.get("pixel_auroc", 0.0),
                    "pixel_ap": "%.6f" % metrics.get("pixel_ap", 0.0),
                    "num_test_images": str(metrics.get("num_test_images", "")),
                    "num_anomaly_images": str(metrics.get("num_anomaly_images", "")),
                }
            )
            _write_summary(summary_path, summary_rows)

    if summary_rows:
        print("", flush=True)
        print("summary:", summary_path, flush=True)


if __name__ == "__main__":
    main()

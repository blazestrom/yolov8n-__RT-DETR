"""Evaluate YOLOv8n and write a metrics report.

Run after training the model:
    python evaluate.py
"""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "datasets" / "idd_detection_yolo" / "data.yaml"


def parse_args():
    parser = ArgumentParser(description="Evaluate trained YOLOv8 model.")
    parser.add_argument("--models", nargs="+", default=["yolov8n"])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def model_stats(model, weights: Path):
    parameters = sum(parameter.numel() for parameter in model.model.parameters())
    return {
        "parameters": parameters,
        "parameters_m": round(parameters / 1_000_000, 2),
        "weights_mb": round(weights.stat().st_size / (1024 * 1024), 2),
    }


def weights_for(name: str) -> Path:
    """Use the new named run first, then the original YOLOv8n training run."""
    candidates = [ROOT / "runs" / "detect" / name / "weights" / "best.pt"]
    if name == "yolov8n":
        # Existing work from the original trainer used src/runs/detect/train.
        candidates.append(ROOT / "src" / "runs" / "detect" / "train" / "weights" / "best.pt")
    return next((path for path in candidates if path.is_file()), candidates[0])


if __name__ == "__main__":
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {args.data}")

    rows = []
    for name in args.models:
        weights = weights_for(name)
        if not weights.is_file():
            print(f"Skipping {name}: trained weights not found at {weights}")
            continue

        model = YOLO(str(weights))
        metrics = model.val(
            data=str(args.data), imgsz=args.imgsz, batch=args.batch, device=args.device
        )
        row = {
            "model": name,
            **model_stats(model, weights),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "map50": round(float(metrics.box.map50), 4),
            "map50_95": round(float(metrics.box.map), 4),
            "preprocess_ms_per_image": round(float(metrics.speed["preprocess"]), 3),
            "inference_ms_per_image": round(float(metrics.speed["inference"]), 3),
            "postprocess_ms_per_image": round(float(metrics.speed["postprocess"]), 3),
        }
        rows.append(row)

    if not rows:
        raise FileNotFoundError("No trained weights found. Train a model first with train.py.")

    output_dir = ROOT / "experiments" / "model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (output_dir / "yolov8_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=fields).writeheader()
        csv.DictWriter(file, fieldnames=fields).writerows(rows)
    with (output_dir / "yolov8_comparison.json").open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)

    print("\nYOLOv8 comparison")
    for row in rows:
        print(
            f"{row['model']}: mAP50-95={row['map50_95']}, "
            f"mAP50={row['map50']}, inference={row['inference_ms_per_image']} ms/image, "
            f"parameters={row['parameters_m']}M"
        )
    print(f"\nReports saved to: {output_dir}")

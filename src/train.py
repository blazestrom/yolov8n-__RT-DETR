"""Train a YOLOv8 detector with repeatable settings.

Examples:
    python train.py --model yolov8n
    python train.py --model yolov8n --epochs 50 --batch 8
"""

from argparse import ArgumentParser
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "datasets" / "idd_detection_yolo" / "data.yaml"


def parse_args():
    parser = ArgumentParser(description="Train a YOLOv8 model on the IDD dataset.")
    parser.add_argument("--model", choices=("yolov8n",), default="yolov8n")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default=None, help="For example: 0 for GPU or cpu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {args.data}")

    # The names make runs easy to compare: runs/detect/yolov8n and yolov8m.
    model = YOLO(f"{args.model}.pt")
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        project=str(ROOT / "runs" / "detect"),
        name=args.model,
        exist_ok=True,
        device=args.device,
    )

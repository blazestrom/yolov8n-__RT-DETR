"""Train Faster R-CNN on the IDD dataset already stored in YOLO format.

Examples:
    python train_faster_rcnn.py --epochs 10 --batch 1 --device cuda
    python train_faster_rcnn.py --epochs 10 --weights none --device cpu
"""

from argparse import ArgumentParser
from pathlib import Path
import random

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import pil_to_tensor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "datasets" / "idd_detection_yolo"
NUM_CLASSES = 11  # 10 IDD categories plus Faster R-CNN's background class 0.


class YoloDetectionDataset(Dataset):
    """Reads the project's image/label folders without converting the data."""

    def __init__(self, root: Path, split: str):
        self.image_dir = root / "images" / split
        self.label_dir = root / "labels" / split
        self.images = sorted(
            path for path in self.image_dir.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not self.images:
            raise FileNotFoundError(f"No images found in {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        with Image.open(image_path) as pil_image:
            image = pil_to_tensor(pil_image.convert("RGB")).float().div(255)
        _, height, width = image.shape

        boxes, labels = [], []
        label_path = self.label_dir / f"{image_path.stem}.txt"
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                class_id, xc, yc, box_width, box_height = map(float, parts)
                x1 = max(0.0, (xc - box_width / 2) * width)
                y1 = max(0.0, (yc - box_height / 2) * height)
                x2 = min(float(width), (xc + box_width / 2) * width)
                y2 = min(float(height), (yc + box_height / 2) * height)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    # YOLO is zero-based; Faster R-CNN reserves label zero for background.
                    labels.append(int(class_id) + 1)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([index]),
        }
        target["area"] = (
            (target["boxes"][:, 2] - target["boxes"][:, 0])
            * (target["boxes"][:, 3] - target["boxes"][:, 1])
        )
        target["iscrowd"] = torch.zeros((len(boxes),), dtype=torch.int64)
        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


def parse_args():
    parser = ArgumentParser(description="Train Faster R-CNN on IDD YOLO-format labels.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=1, help="Use 1 on a 4 GB GPU.")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--device", default=None, help="cuda, cpu, or cuda:0")
    parser.add_argument("--weights", choices=("pretrained", "none"), default="pretrained")
    parser.add_argument("--min-size", type=int, default=640)
    parser.add_argument("--max-size", type=int, default=1136)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=1, help="Validate every N epochs.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "faster_rcnn")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def box_iou(boxes_a, boxes_b):
    """Pairwise IoU for boxes in xyxy format."""
    if not len(boxes_a) or not len(boxes_b):
        return torch.zeros((len(boxes_a), len(boxes_b)))
    top_left = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=2)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    return intersection / (area_a[:, None] + area_b[None, :] - intersection).clamp(min=1e-8)


def average_precision(predictions, ground_truth, class_id, iou_threshold):
    """AP from score-ranked detections for one class and one IoU threshold."""
    class_ground_truth = {}
    for image_id, labels, boxes in ground_truth:
        class_boxes = boxes[labels == class_id]
        if class_boxes.numel():
            class_ground_truth[image_id] = class_boxes
    total_ground_truth = sum(len(boxes) for boxes in class_ground_truth.values())
    if total_ground_truth == 0:
        return None

    detections = sorted(
        (item for item in predictions if item[1] == class_id), key=lambda item: item[2], reverse=True
    )
    matched = {image_id: torch.zeros(len(boxes), dtype=torch.bool) for image_id, boxes in class_ground_truth.items()}
    true_positive, false_positive = [], []
    for image_id, _, _, predicted_box in detections:
        gt_boxes = class_ground_truth.get(image_id)
        if gt_boxes is None:
            true_positive.append(0)
            false_positive.append(1)
            continue
        ious = box_iou(predicted_box.unsqueeze(0), gt_boxes).squeeze(0)
        best_iou, best_index = (ious.max(dim=0) if len(ious) else (torch.tensor(0.0), torch.tensor(0)))
        if best_iou >= iou_threshold and not matched[image_id][best_index]:
            matched[image_id][best_index] = True
            true_positive.append(1)
            false_positive.append(0)
        else:
            true_positive.append(0)
            false_positive.append(1)

    if not true_positive:
        return 0.0
    tp = torch.tensor(true_positive).cumsum(0).float()
    fp = torch.tensor(false_positive).cumsum(0).float()
    recall = tp / total_ground_truth
    precision = tp / (tp + fp)
    # Interpolated area under the precision-recall curve.
    recall = torch.cat((torch.tensor([0.0]), recall, torch.tensor([1.0])))
    precision = torch.cat((torch.tensor([0.0]), precision, torch.tensor([0.0])))
    for index in range(len(precision) - 1, 0, -1):
        precision[index - 1] = max(precision[index - 1], precision[index])
    return float(((recall[1:] - recall[:-1]) * precision[1:]).sum())


@torch.inference_mode()
def validate(model, loader, device, score_threshold):
    """Return detection metrics on the validation split.

    mAP@50-90 averages AP at IoU thresholds 0.50, 0.55, ..., 0.90.
    Precision and recall use confidence >= --score-threshold and IoU 0.50.
    """
    model.eval()
    predictions, ground_truth = [], []
    precision_tp = precision_fp = recall_ground_truth = 0
    for images, targets in loader:
        outputs = model([image.to(device) for image in images])
        for image, target, output in zip(images, targets, outputs):
            image_id = int(target["image_id"].item())
            gt_boxes, gt_labels = target["boxes"].cpu(), target["labels"].cpu()
            ground_truth.append((image_id, gt_labels, gt_boxes))
            recall_ground_truth += len(gt_boxes)
            pred_boxes = output["boxes"].detach().cpu()
            pred_labels = output["labels"].detach().cpu()
            pred_scores = output["scores"].detach().cpu()
            for label, score, box in zip(pred_labels.tolist(), pred_scores.tolist(), pred_boxes):
                predictions.append((image_id, label, score, box))

            # Greedy class-aware matching for one reported precision/recall point.
            used = torch.zeros(len(gt_boxes), dtype=torch.bool)
            kept = torch.where(pred_scores >= score_threshold)[0]
            for pred_index in kept:
                same_class = (gt_labels == pred_labels[pred_index]) & ~used
                candidates = torch.where(same_class)[0]
                if len(candidates):
                    ious = box_iou(pred_boxes[pred_index].unsqueeze(0), gt_boxes[candidates]).squeeze(0)
                    best_iou, local_index = ious.max(dim=0)
                    if best_iou >= 0.5:
                        used[candidates[local_index]] = True
                        precision_tp += 1
                        continue
                precision_fp += 1

    map_by_threshold = []
    for threshold in torch.arange(0.50, 0.91, 0.05).tolist():
        aps = [average_precision(predictions, ground_truth, class_id, threshold) for class_id in range(1, NUM_CLASSES)]
        map_by_threshold.append(sum(ap for ap in aps if ap is not None) / sum(ap is not None for ap in aps))
    return {
        "precision": precision_tp / max(1, precision_tp + precision_fp),
        "recall": precision_tp / max(1, recall_ground_truth),
        "map50": map_by_threshold[0],
        "map50_90": sum(map_by_threshold) / len(map_by_threshold),
    }


def main():
    args = parse_args()
    if not (args.data / "images" / "train").is_dir():
        raise FileNotFoundError(f"Expected YOLO dataset folder at: {args.data}")
    if args.epochs < 1 or args.batch < 1:
        raise ValueError("--epochs and --batch must both be positive.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_set = YoloDetectionDataset(args.data, "train")
    val_set = YoloDetectionDataset(args.data, "val")
    train_loader = DataLoader(
        train_set, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        pin_memory=device.type == "cuda", collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch, shuffle=False, num_workers=args.workers,
        pin_memory=device.type == "cuda", collate_fn=collate_fn,
    )
    print(f"Device: {device}; train images: {len(train_set)}; val images: {len(val_set)}")

    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if args.weights == "pretrained" else None
    model = fasterrcnn_resnet50_fpn(weights=weights, min_size=args.min_size, max_size=args.max_size)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    model.to(device)

    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr, momentum=0.9, weight_decay=0.0005,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    args.output.mkdir(parents=True, exist_ok=True)
    best_map = float("-inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, (images, targets) in enumerate(train_loader, start=1):
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}: {loss.item()}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if step % 50 == 0 or step == len(train_loader):
                print(f"Epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} loss={loss.item():.4f}")

        epoch_loss = running_loss / len(train_loader)
        scheduler.step()
        metrics = None
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = validate(model, val_loader, device, args.score_threshold)
            print(
                f"Validation: precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, "
                f"mAP@50={metrics['map50']:.4f}, mAP@50-90={metrics['map50_90']:.4f}"
            )
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "class_names": ["background", "person", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "autorickshaw", "traffic_sign", "animal"],
            "args": vars(args),
            "train_loss": epoch_loss,
            "metrics": metrics,
        }
        torch.save(checkpoint, args.output / "last.pth")
        current_map = metrics["map50_90"] if metrics is not None else float("-inf")
        if current_map >= best_map:
            best_map = current_map
            torch.save(checkpoint, args.output / "best.pth")
        print(f"Epoch {epoch}: mean train loss={epoch_loss:.4f}; best mAP@50-90={best_map:.4f}")

    print(f"Training complete. Checkpoints: {args.output}")


if __name__ == "__main__":
    main()

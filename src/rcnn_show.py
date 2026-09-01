"""Run Faster R-CNN inference on a video file and display or save the results.

This script mimics the behavior of show.py but is specifically written for the
Faster R-CNN model trained using PyTorch and torchvision.

Usage:
    python src/rcnn_show.py --weights "C:\\Users\\piyus\\OneDrive\\Desktop\\mi\\best.pt" --source "C:\\Users\\piyus\\OneDrive\\Desktop\\mi\\Data\\inference_vid.mp4"
"""

from argparse import ArgumentParser, ArgumentTypeError
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT.parent / "Data" / "deshcam1.mp4"
DEFAULT_WEIGHTS = Path(r"C:\Users\piyus\OneDrive\Desktop\mi\best.pt")
NUM_CLASSES = 11  # 10 IDD categories + 1 background category

# Standard class names from training script
CLASS_NAMES = [
    "background",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "autorickshaw",
    "traffic_sign",
    "animal",
]

# Generate stable random colors for each class for visualization
random.seed(42)
COLORS = [
    (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    for _ in range(100)
]

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise ArgumentTypeError('Boolean value expected.')

def parse_args():
    parser = ArgumentParser(description="Faster R-CNN Video Inference")
    parser.add_argument(
        "--weights",
        type=str,
        default=str(DEFAULT_WEIGHTS),
        help=r"Path to model weights (.pth or .pt file). Default: C:\Users\piyus\OneDrive\Desktop\mi\best.pt",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=str(DEFAULT_VIDEO),
        help=r"Path to the input video file. Default: C:\Users\piyus\OneDrive\Desktop\mi\Data\deshcam1.mp4",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.6,
        help="Confidence threshold for detections (default: 0.6)."
    )
    parser.add_argument(
        "--save",
        type=str2bool,
        default=True,
        help="Whether to save the annotated video (default: True)."
    )
    parser.add_argument(
        "--show",
        type=str2bool,
        default=True,
        help="Whether to show the video frames during inference (default: True)."
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device to run on (e.g. cuda, cpu). Auto-detected if not specified."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        # Keep results alongside Ultralytics show.py output.
        default=ROOT / "runs" / "detect" / "predict",
        help="Directory to save the output video."
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=640,
        help="Minimum size for Faster R-CNN input resizing (default: 640)."
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=1136,
        help="Maximum size for Faster R-CNN input resizing (default: 1136)."
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Process at most this many frames (0 processes the whole video)."
    )
    return parser.parse_args()


def load_model(weights_path: Path, device: torch.device, min_size: int, max_size: int):
    """Load Faster R-CNN model and weights."""
    print(f"Loading weights from: {weights_path}")
    # This is a locally supplied model checkpoint.  `weights_only=False` keeps
    # compatibility with the metadata saved by the training script on PyTorch
    # versions where the default changed.
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)

    # Determine backbone and number of classes from checkpoint
    backbone = "resnet50"
    num_classes = NUM_CLASSES
    class_names = CLASS_NAMES

    if isinstance(checkpoint, dict):
        if "config" in checkpoint and "model" in checkpoint["config"]:
            model_config = checkpoint["config"]["model"]
            if model_config.get("backbone") == "mobilenet_320":
                backbone = "mobilenet_320"
        
        if "classes" in checkpoint:
            classes = checkpoint["classes"]
            if "background" not in classes:
                class_names = ["background"] + list(classes)
            else:
                class_names = list(classes)
            num_classes = len(class_names)
        elif "class_names" in checkpoint:
            class_names = checkpoint["class_names"]
            num_classes = len(class_names)

    print(f"Detected backbone: {backbone} | Number of classes: {num_classes}")

    print(f"Initializing Faster R-CNN model structure...")
    if backbone == "mobilenet_320":
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
        model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, min_size=min_size, max_size=max_size)
    else:
        model = fasterrcnn_resnet50_fpn(weights=None, min_size=min_size, max_size=max_size)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Load weights
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif isinstance(checkpoint, dict) and "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)

    # Ensure class_names is a list
    if isinstance(class_names, dict):
        class_names = [class_names[i] for i in sorted(class_names.keys())]
    elif not isinstance(class_names, list):
        class_names = list(class_names)

    model.to(device)
    model.eval()
    return model, class_names


def find_weights(user_weights_path=None):
    """Helper to find the trained weights file."""
    if user_weights_path:
        p = Path(user_weights_path)
        if p.is_file():
            return p
        # Check relative to root
        p_rel = ROOT / user_weights_path
        if p_rel.is_file():
            return p_rel

    # List of candidate paths to search
    candidates = [
        DEFAULT_WEIGHTS,
        ROOT / "runs" / "faster_rcnn" / "best.pth",
        ROOT / "runs" / "faster_rcnn" / "best.pt",
        ROOT / "src" / "runs" / "faster_rcnn" / "best.pth",
        ROOT / "src" / "runs" / "faster_rcnn" / "best.pt",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    # Return default weights path if none found
    return DEFAULT_WEIGHTS


def find_source(user_source_path=None):
    """Helper to find the video source file."""
    if user_source_path:
        p = Path(user_source_path)
        if p.is_file():
            return p
        # Check relative to root
        p_rel = ROOT / user_source_path
        if p_rel.is_file():
            return p_rel

    # Default candidates
    candidates = [
        DEFAULT_VIDEO,
        ROOT.parent / "deshcam1.mp4",
        ROOT / "deshcam1.mp4",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    # Return default path if not found
    return DEFAULT_VIDEO


def main():
    args = parse_args()

    # Determine device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Find weights and source video
    weights_path = find_weights(args.weights)
    if not weights_path.is_file():
        print(f"Warning: Specified weights file not found at {weights_path}")
        print("Looking for any .pt or .pth weights in runs...")
        possible_weights = list(ROOT.glob("**/best.pt")) + list(ROOT.glob("**/best.pth"))
        if possible_weights:
            weights_path = possible_weights[0]
            print(f"Found alternative weights file: {weights_path}")
        else:
            raise FileNotFoundError(
                f"Could not find model weights file at {weights_path}. Please specify correct path via --weights"
            )

    source_path = find_source(args.source)
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Source video file not found at: {source_path}. Please check your --source parameter."
        )

    # Load model
    model, class_names = load_model(weights_path, device, args.min_size, args.max_size)

    # Open video capture
    print(f"Opening video source: {source_path}")
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open video file: {source_path}")

    # Video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 30.0

    print(f"Video Properties: Resolution: {width}x{height} | FPS: {fps} | Total Frames: {total_frames}")

    # Prepare video writer
    writer = None
    if args.save:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / f"{source_path.stem}_predict.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        print(f"Saving output video to: {output_path}")

    # Inference loop
    processed_frames = 0
    try:
        while cap.isOpened():
                if args.max_frames and processed_frames >= args.max_frames:
                    break
                ret, frame = cap.read()
                if not ret:
                    break

                # Preprocess frame: convert to RGB and to tensor
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().div(255.0)

                # Inference
                with torch.no_grad():
                    predictions = model([frame_tensor.to(device)])

                # Extract detections
                boxes = predictions[0]["boxes"].cpu().numpy()
                labels = predictions[0]["labels"].cpu().numpy()
                scores = predictions[0]["scores"].cpu().numpy()

                # Filter by confidence
                mask = scores >= args.conf
                boxes = boxes[mask]
                labels = labels[mask]
                scores = scores[mask]

                # Draw bounding boxes and labels on the frame
                for box, label, score in zip(boxes, labels, scores):
                    x1, y1, x2, y2 = map(int, box)
                    color = COLORS[label % len(COLORS)]

                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Label text
                    class_name = class_names[label] if label < len(class_names) else f"Class {label}"
                    label_text = f"{class_name} {score:.2f}"

                    # Text size for rectangle background
                    (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

                    # Adjust text y position if it's too close to the top of the image
                    text_y = max(y1, h + 10)

                    # Draw label background and text
                    cv2.rectangle(frame, (x1, text_y - h - 4), (x1 + w, text_y + 4), color, -1)
                    cv2.putText(
                        frame,
                        label_text,
                        (x1, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                # Save frame
                if writer:
                    writer.write(frame)

                # Show frame
                if args.show:
                    cv2.imshow("Faster R-CNN Inference", frame)
                    # Press 'q' to exit early
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("\nInference aborted by user.")
                        break

                processed_frames += 1
                if total_frames and (processed_frames % 30 == 0 or processed_frames == total_frames):
                    print(f"Processed {processed_frames}/{total_frames} frames", end="\r", flush=True)

    finally:
        # Release resources
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print(f"\nFinished processing {processed_frames} frame(s).")


if __name__ == "__main__":
    main()

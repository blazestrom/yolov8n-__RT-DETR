"""Run combined inference with both YOLO and Faster R-CNN on a single video file.

This script implements:
1. Loading YOLO (from Ultralytics) and Faster R-CNN (from torchvision).
2. Normalizing and dynamically mapping Faster R-CNN class indices to YOLO class indices by name.
3. Running frame-by-frame inference using both models on GPU/CPU.
4. Overlapping box resolution using Intersection over Union (IoU).
5. Near vs. Far object selection using a hybrid heuristic:
   - Near objects: Large box area or lower vertical position in frame (uses YOLO).
   - Far objects: Small box area and higher vertical position in frame (uses Faster R-CNN).
6. Visualization of predictions (overlaid or merged).
"""

from argparse import ArgumentParser, ArgumentTypeError
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = Path(r"C:\Users\piyus\OneDrive\Desktop\mi\Data\deshcam1.mp4")
DEFAULT_YOLO_WEIGHTS = ROOT / "runs" / "detect" / "yolov8n" / "weights" / "best.pt"
DEFAULT_RCNN_WEIGHTS = Path(r"C:\Users\piyus\OneDrive\Desktop\mi\best.pt")

# Color map for visualization
COLOR_YOLO = (0, 255, 0)       # Green
COLOR_RCNN = (255, 100, 0)     # Blue/Cyan in BGR
COLOR_COMBINED_Y = (0, 200, 100) # Green-ish
COLOR_COMBINED_R = (255, 200, 0) # Cyan-ish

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
    parser = ArgumentParser(description="Combined YOLO & Faster R-CNN Inference")
    parser.add_argument(
        "--yolo-weights",
        type=str,
        default=str(DEFAULT_YOLO_WEIGHTS),
        help="Path to YOLO weights (.pt file)."
    )
    parser.add_argument(
        "--rcnn-weights",
        type=str,
        default=str(DEFAULT_RCNN_WEIGHTS),
        help="Path to Faster R-CNN weights (.pt or .pth file)."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=str(DEFAULT_VIDEO),
        help="Path to the input video file."
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold for detections (default: 0.5)."
    )
    parser.add_argument(
        "--iou-thresh",
        type=float,
        default=0.5,
        help="IoU threshold for matching boxes (default: 0.5)."
    )
    parser.add_argument(
        "--near-thresh-area",
        type=float,
        default=0.015,
        help="Near threshold based on box area fraction of frame (default: 0.015)."
    )
    parser.add_argument(
        "--near-thresh-y2",
        type=float,
        default=0.65,
        help="Near threshold based on bottom y-coordinate fraction of frame (default: 0.65)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["yolo", "rcnn", "both", "combined"],
        default="combined",
        help="Visualization mode: yolo, rcnn, both (overlay both), or combined (fused)."
    )
    parser.add_argument(
        "--resolve-by",
        type=str,
        choices=["distance", "confidence"],
        default="distance",
        help="Method to resolve overlapping detections: distance (near/far) or confidence (highest score)."
    )
    parser.add_argument(
        "--strict",
        type=str2bool,
        default=False,
        help="Strict mode: discard unmatched YOLO if far, or unmatched R-CNN if near (default: False)."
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
        "--max-frames",
        type=int,
        default=0,
        help="Process at most this many frames (0 processes the whole video)."
    )
    return parser.parse_args()


def load_rcnn_model(weights_path: Path, device: torch.device):
    """Load Faster R-CNN model and weights."""
    print(f"Loading Faster R-CNN weights from: {weights_path}")
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)

    backbone = "resnet50"
    
    # Standard class names
    class_names = [
        "background", "person", "rider", "car", "truck", "bus", 
        "motorcycle", "bicycle", "autorickshaw", "traffic_sign", "animal"
    ]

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
        elif "class_names" in checkpoint:
            class_names = checkpoint["class_names"]

    num_classes = len(class_names)
    print(f"Faster R-CNN backbone: {backbone} | Classes: {num_classes}")

    if backbone == "mobilenet_320":
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
        model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, min_size=640, max_size=1136)
    else:
        model = fasterrcnn_resnet50_fpn(weights=None, min_size=640, max_size=1136)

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

    model.to(device)
    model.eval()
    return model, class_names


def calculate_iou(box1, box2):
    """Calculate Intersection over Union (IoU) of two boxes [x1, y1, x2, y2]."""
    x1_i = max(box1[0], box2[0])
    y1_i = max(box1[1], box2[1])
    x2_i = min(box1[2], box2[2])
    y2_i = min(box1[3], box2[3])
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
        
    intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - intersection_area
    
    if union_area <= 0:
        return 0.0
    return intersection_area / union_area


def normalize_name(name):
    """Normalize class name for match checking."""
    return name.lower().replace("_", "").replace(" ", "")


def get_rcnn_to_yolo_mapping(rcnn_classes, yolo_classes):
    """Map R-CNN class indices to YOLO class indices by class name comparison."""
    mapping = {}
    normalized_yolo = [normalize_name(name) for name in yolo_classes]
    
    for r_idx, r_name in enumerate(rcnn_classes):
        r_norm = normalize_name(r_name)
        if r_norm in normalized_yolo:
            y_idx = normalized_yolo.index(r_norm)
            mapping[r_idx] = y_idx
        else:
            mapping[r_idx] = None
    return mapping


def merge_detections(yolo_boxes, yolo_scores, yolo_labels, yolo_classes,
                     rcnn_boxes, rcnn_scores, rcnn_labels, rcnn_classes,
                     frame_width, frame_height,
                     conf_thresh, iou_thresh,
                     near_thresh_area, near_thresh_y2,
                     rcnn_to_yolo_map,
                     resolve_by="distance", strict=False):
    """Combine detections from YOLO and Faster R-CNN using IoU and distance heuristics."""
    # 1. Filter YOLO by confidence
    y_keep = yolo_scores >= conf_thresh
    y_boxes = yolo_boxes[y_keep]
    y_scores = yolo_scores[y_keep]
    y_labels = yolo_labels[y_keep]
    
    # 2. Filter R-CNN by confidence
    r_keep = rcnn_scores >= conf_thresh
    r_boxes = rcnn_boxes[r_keep]
    r_scores = rcnn_scores[r_keep]
    r_labels_raw = rcnn_labels[r_keep]
    
    # Map R-CNN classes to YOLO classes or keep R-CNN originals
    r_labels_mapped = []
    r_is_mapped = []
    for lbl in r_labels_raw:
        mapped_lbl = rcnn_to_yolo_map.get(lbl)
        if mapped_lbl is not None:
            r_labels_mapped.append(mapped_lbl)
            r_is_mapped.append(True)
        else:
            r_labels_mapped.append(lbl)
            r_is_mapped.append(False)
            
    frame_area = frame_width * frame_height
    
    # Helper to check if a bounding box is considered "near"
    def check_is_near(box):
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        rel_area = area / frame_area
        rel_y2 = y2 / frame_height
        return (rel_area > near_thresh_area) or (rel_y2 > near_thresh_y2)

    # Wrap predictions in dicts
    y_dets = [
        {
            "box": box, 
            "score": score, 
            "label": label, 
            "class_name": yolo_classes[label],
            "model": "YOLO", 
            "is_near": check_is_near(box), 
            "matched": False
        }
        for box, score, label in zip(y_boxes, y_scores, y_labels)
    ]
    
    r_dets = [
        {
            "box": box, 
            "score": score, 
            "label": label, 
            "class_name": yolo_classes[label] if mapped else rcnn_classes[label],
            "model": "RCNN", 
            "is_near": check_is_near(box), 
            "matched": False
        }
        for box, score, label, mapped in zip(r_boxes, r_scores, r_labels_mapped, r_is_mapped)
    ]
    
    final_detections = []
    
    # 3. Match boxes using IoU
    for y_det in y_dets:
        best_iou = 0.0
        best_r_idx = -1
        
        for r_idx, r_det in enumerate(r_dets):
            if r_det["matched"]:
                continue
            iou = calculate_iou(y_det["box"], r_det["box"])
            if iou > best_iou:
                best_iou = iou
                best_r_idx = r_idx
                
        if best_iou >= iou_thresh:
            y_det["matched"] = True
            r_dets[best_r_idx]["matched"] = True
            r_det = r_dets[best_r_idx]
            
            # Match resolution
            if resolve_by == "distance":
                # If either says near, use YOLO. If both say far, use R-CNN
                is_near = y_det["is_near"] or r_det["is_near"]
                if is_near:
                    final_detections.append(y_det)
                else:
                    final_detections.append(r_det)
            else:  # resolve_by == "confidence"
                if y_det["score"] >= r_det["score"]:
                    final_detections.append(y_det)
                else:
                    final_detections.append(r_det)
        else:
            # Unmatched YOLO
            if not strict or y_det["is_near"]:
                final_detections.append(y_det)
                
    # Add unmatched R-CNN
    for r_det in r_dets:
        if not r_det["matched"]:
            if not strict or not r_det["is_near"]:
                final_detections.append(r_det)
                
    return final_detections


def draw_box(frame, box, class_name, score, color, label_prefix=""):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    label_text = f"{label_prefix}{class_name} {score:.2f}"
    
    (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    text_y = max(y1, h + 10)
    
    cv2.rectangle(frame, (x1, text_y - h - 4), (x1 + w, text_y + 4), color, -1)
    cv2.putText(
        frame,
        label_text,
        (x1, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def main():
    args = parse_args()
    
    # Determine device
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    
    # Validate weights path
    yolo_weights = Path(args.yolo_weights)
    rcnn_weights = Path(args.rcnn_weights)
    source_path = Path(args.source)
    
    if not yolo_weights.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {yolo_weights}")
    if not rcnn_weights.is_file():
        raise FileNotFoundError(f"Faster R-CNN weights not found: {rcnn_weights}")
    if not source_path.is_file():
        raise FileNotFoundError(f"Video file not found: {source_path}")
        
    # Load Models
    print(f"Loading YOLO model from: {yolo_weights}")
    yolo_model = YOLO(str(yolo_weights))
    yolo_classes = list(yolo_model.names.values())
    print(f"YOLO classes: {yolo_classes}")
    
    rcnn_model, rcnn_classes = load_rcnn_model(rcnn_weights, device)
    print(f"Faster R-CNN classes: {rcnn_classes}")
    
    # Map R-CNN classes to YOLO classes
    rcnn_to_yolo_map = get_rcnn_to_yolo_mapping(rcnn_classes, yolo_classes)
    
    # Open Video
    print(f"Opening video: {source_path}")
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open video: {source_path}")
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        fps = 30.0
        
    print(f"Video Properties: {width}x{height} | {fps} FPS | {total_frames} Total Frames")
    
    # Output Setup
    writer = None
    if args.save:
        output_dir = ROOT / "runs" / "detect" / "predict"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{source_path.stem}_{args.mode}_fused.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        print(f"Output video will be saved to: {output_path}")
        
    processed_frames = 0
    start_time = time.time()
    
    try:
        while cap.isOpened():
            if args.max_frames and processed_frames >= args.max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_disp = frame.copy()
            
            # --- 1. YOLO Inference ---
            yolo_results = yolo_model(frame, verbose=False)
            y_result = yolo_results[0]
            yolo_boxes = y_result.boxes.xyxy.cpu().numpy()
            yolo_scores = y_result.boxes.conf.cpu().numpy()
            yolo_labels = y_result.boxes.cls.cpu().numpy().astype(int)
            
            # --- 2. Faster R-CNN Inference ---
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().div(255.0)
            
            with torch.no_grad():
                rcnn_predictions = rcnn_model([frame_tensor.to(device)])
                
            rcnn_boxes = rcnn_predictions[0]["boxes"].cpu().numpy()
            rcnn_labels = rcnn_predictions[0]["labels"].cpu().numpy()
            rcnn_scores = rcnn_predictions[0]["scores"].cpu().numpy()
            
            # --- 3. Process & Draw Based on Mode ---
            if args.mode == "yolo":
                for box, score, label in zip(yolo_boxes, yolo_scores, yolo_labels):
                    if score >= args.conf:
                        draw_box(frame_disp, box, yolo_classes[label], score, COLOR_YOLO, "YOLO: ")
            elif args.mode == "rcnn":
                for box, score, label in zip(rcnn_boxes, rcnn_scores, rcnn_labels):
                    if score >= args.conf:
                        draw_box(frame_disp, box, rcnn_classes[label], score, COLOR_RCNN, "RCNN: ")
            elif args.mode == "both":
                # Draw both overlaid so user can compare
                for box, score, label in zip(yolo_boxes, yolo_scores, yolo_labels):
                    if score >= args.conf:
                        draw_box(frame_disp, box, yolo_classes[label], score, COLOR_YOLO, "Y: ")
                for box, score, label in zip(rcnn_boxes, rcnn_scores, rcnn_labels):
                    if score >= args.conf:
                        draw_box(frame_disp, box, rcnn_classes[label], score, COLOR_RCNN, "R: ")
            elif args.mode == "combined":
                # Perform the merging logic
                merged = merge_detections(
                    yolo_boxes, yolo_scores, yolo_labels, yolo_classes,
                    rcnn_boxes, rcnn_scores, rcnn_labels, rcnn_classes,
                    width, height,
                    args.conf, args.iou_thresh,
                    args.near_thresh_area, args.near_thresh_y2,
                    rcnn_to_yolo_map,
                    args.resolve_by, args.strict
                )
                
                # Draw combined boxes
                for det in merged:
                    box = det["box"]
                    score = det["score"]
                    class_name = det["class_name"]
                    model_src = det["model"]
                    
                    color = COLOR_COMBINED_Y if model_src == "YOLO" else COLOR_COMBINED_R
                    prefix = "Y: " if model_src == "YOLO" else "R: "
                    draw_box(frame_disp, box, class_name, score, color, prefix)
                    
            # --- 4. Save and Show ---
            if writer:
                writer.write(frame_disp)
                
            if args.show:
                cv2.imshow("Combined YOLO vs Faster R-CNN", frame_disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\nAborted by user.")
                    break
                    
            processed_frames += 1
            if total_frames and (processed_frames % 10 == 0 or processed_frames == total_frames):
                elapsed = time.time() - start_time
                fps_curr = processed_frames / elapsed
                print(f"Processed {processed_frames}/{total_frames} frames | Speed: {fps_curr:.1f} FPS", end="\r", flush=True)
                
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print(f"\nCompleted! Processed {processed_frames} frames.")
        if args.save:
            print(f"Saved fused video results to: {output_path}")

if __name__ == "__main__":
    main()

# Walkthrough: Combined YOLO and Faster R-CNN Object Detection

We have successfully implemented, tested, and benchmarked the combined object detection setup.

## Implemented Files
1. **[`src/combined_show.py`](file:///c:/Users/piyus/OneDrive/Desktop/mi/neoai/src/combined_show.py)**: The main script that handles combined inference, name-based class mapping, IoU matching, near-far distance heuristic, and visual overlays. It points directly to the new 30-epoch YOLO weights.
2. **[`src/show.py`](file:///c:/Users/piyus/OneDrive/Desktop/mi/neoai/src/show.py)**: The standard YOLO inference visualizer, updated to point to the new 30-epoch YOLO weights.
3. **[`src/benchmark.py`](file:///c:/Users/piyus/OneDrive/Desktop/mi/neoai/src/benchmark.py)**: The benchmarking script which evaluates both models one-by-one under identical settings.
4. **[`benchmark_report.md`](file:///c:/Users/piyus/OneDrive/Desktop/mi/neoai/benchmark_report.md)**: The saved Markdown report containing the comparative results.
5. **[`task.md`](file:///c:/Users/piyus/OneDrive/Desktop/mi/neoai/task.md)**: Checklist tracking the implementation progress.

---

## Benchmarking Results (30-Epoch YOLO vs. Faster R-CNN)

Here are the updated evaluation results computed by running both models on the IDD Validation dataset (73 images) and the test video `deshcam1.mp4` (first 100 frames at $1920 \times 1080$ resolution) on a GPU (`CUDA`):

| Parameter / Metric | YOLOv8n (30 Epochs) | Faster R-CNN (MobileNet) | Winner / Notes |
|---|---|---|---|
| **Precision** | **0.6953** *(was 0.5749)* | 0.3762 | **YOLOv8n** (+0.12 improvement) |
| **Recall** | **0.4165** *(was 0.3200)* | 0.1610 | **YOLOv8n** (+0.09 improvement) |
| **mAP@50** | **0.4663** *(was 0.3465)* | 0.1128 | **YOLOv8n** (+0.12 improvement) |
| **mAP@50-95** (COCO mAP) | **0.2993** *(was 0.2170)* | 0.0616 | **YOLOv8n** (+0.08 improvement) |
| **Validation Image Latency** | **2.84 ms** / image | 66.54 ms / image | **YOLOv8n** (23x faster) |
| **Video Frame Latency (1080p)** | **28.92 ms** / frame | 44.21 ms / frame | **YOLOv8n** (1.5x faster) |
| **Video Inference Speed (FPS)** | **34.57 FPS** | 22.62 FPS | **YOLOv8n** (Real-time) |
| **Avg. Objects Detected / Frame** | **12.03** *(was 6.91)* | 8.60 | **YOLOv8n** detects more targets |

### Key Insights

1. **Massive Quality Boost from 30 Epochs**:
   * Training YOLOv8n for 30 epochs boosted its **Precision** from ~57.5% to **69.5%**, and **mAP@50** from ~34.6% to **46.6%**.
   * It now detects an average of **12.03 objects per frame** (up from 6.91) while maintaining high precision. It out-performs Faster R-CNN in both speed and overall detection density.

2. **Detection Latency & FPS**:
   * **YOLOv8n** continues to run at a real-time speed of **34.57 FPS** on 1080p video, while Faster R-CNN runs at **22.62 FPS**.

---

## How to Run the Scripts

### 1. Run the Benchmarks
To re-run the benchmark measurements:
```powershell
.venv\Scripts\python.exe src/benchmark.py
```

### 2. Run Combined Inference
This mode resolves overlapping detections based on distance (YOLO for near, Faster R-CNN for far) and shows the combined output.
```powershell
.venv\Scripts\python.exe src/combined_show.py --yolo-weights "runs/detect/yolov8n/weights/best.pt" --rcnn-weights "C:/Users/piyus/OneDrive/Desktop/mi/best.pt" --source "C:/Users/piyus/OneDrive/Desktop/mi/Data/deshcam1.mp4" --mode combined
```

* In `combined` mode:
  - **YOLO** detections are labeled as `Y: <class> <conf>` in **light green**.
  - **Faster R-CNN** detections are labeled as `R: <class> <conf>` in **cyan**.

### 3. Run Overlaid Comparison (`both`)
This mode draws both models' predictions simultaneously with distinct colors (YOLO in **Green**, Faster R-CNN in **Blue**) so you can visually compare what they see in real-time.
```powershell
.venv\Scripts\python.exe src/combined_show.py --yolo-weights "runs/detect/yolov8n/weights/best.pt" --rcnn-weights "C:/Users/piyus/OneDrive/Desktop/mi/best.pt" --source "C:/Users/piyus/OneDrive/Desktop/mi/Data/deshcam1.mp4" --mode both
```

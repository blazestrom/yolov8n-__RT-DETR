# Benchmark Comparison Report: YOLOv8n vs. Faster R-CNN

This report evaluates and compares the performance of the trained **YOLOv8n** model against the **Faster R-CNN** (MobileNet-320 backbone) model. 

* **Validation Dataset**: IDD Validation split (73 images)
* **Test Video**: `deshcam1.mp4` ($1920 \times 1080$, evaluated on the first 100 frames)
* **Hardware Device**: `CUDA`

## Performance Metrics Table

| Parameter / Metric | YOLOv8n | Faster R-CNN (MobileNet) | Winner / Notes |
|---|---|---|---|
| **Precision** | 0.6953 | 0.3762 | YOLOv8n |
| **Recall** | 0.4165 | 0.1610 | YOLOv8n |
| **mAP@50** | 0.4663 | 0.1128 | YOLOv8n |
| **mAP@50-95** (COCO mAP) | 0.2993 | 0.0616 | YOLOv8n |
| **Validation Image Latency** | 2.84 ms / image | 66.54 ms / image | YOLOv8n |
| **Video Frame Latency (1080p)** | 28.92 ms / frame | 44.21 ms / frame | YOLOv8n |
| **Video Inference Speed (FPS)** | 34.57 FPS | 22.62 FPS | YOLOv8n (YOLO is faster) |
| **Avg. Objects Detected / Frame** | 12.03 | 8.60 | - |

## Key Insights

1. **Detection Speed (Latency & FPS)**:
   * **YOLOv8n** is significantly faster than **Faster R-CNN**, reaching `34.57 FPS` on 1080p video, while Faster R-CNN achieves `22.62 FPS`.
   * This confirms our heuristic proposal: YOLOv8n is best suited for real-time/near objects where latency is critical.

2. **Accuracy (mAP, Precision, Recall)**:
   * Look at **mAP@50** and **mAP@50-95** to compare detection quality. Two-stage detectors like Faster R-CNN are usually strong on smaller/farther details, whereas YOLOv8n has been trained for general real-time detection on IDD.

3. **Detection Density**:
   * YOLOv8n detects an average of `12.03` objects per frame compared to Faster R-CNN's `8.60` objects per frame (at confidence threshold 0.5).

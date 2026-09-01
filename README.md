# Indian Road Object Detection using YOLOv8

## Overview

This project focuses on object detection for Indian road environments using the IDD Detection dataset.

The model is trained to detect:

* Person
* Rider
* Car
* Truck
* Bus
* Motorcycle
* Bicycle
* Autorickshaw
* Traffic Sign
* Animal

---

## Dataset

Dataset used:

IDD Detection Dataset

Official Dataset:

https://insaan.iiit.ac.in/datasets/#idd_detection

The dataset is not included in this repository due to its large size (approximately 22 GB).

Please download the dataset separately from the official source.

---

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Model Weights

The trained YOLOv8 model is provided as:

```text
best.pt
```

---

## Running Inference

Update the video path inside:

```text
show.py
```

Example:

```python
from ultralytics import YOLO

model = YOLO("best.pt")

model.predict(
    source="path_to_video.mp4",
    save=True,
    show=True
)
```

Then run:

```bash
python show.py
```

---

## Training

To train the model:

```bash
python src/train.py
```

---

## Project Challenges

During development several issues were investigated:

* Class mismatch in IDD Lite dataset
* Mask annotation inconsistencies
* Incorrect real-world detections
* XML to YOLO conversion
* Duplicate filename handling
* Dataset migration from IDD Lite to IDD Detection
* CUDA environment issues during RT-DETR experimentation

---

## Results

Initial validation metrics:

| Metric    | Value |
| --------- | ----- |
| Precision | 0.575 |
| Recall    | 0.320 |
| mAP50     | 0.347 |
| mAP50-95  | 0.217 |

The model was successfully validated on real-world Indian road videos.
<img width="1688" height="821" alt="new" src="https://github.com/user-attachments/assets/47aafea2-ecb1-4c1a-a387-00a9c8e09dd5" />

---

## Training and Evaluation

Use the project CUDA environment to train the YOLOv8n model:

```powershell
cd src
..\.venv\Scripts\python.exe train.py --model yolov8n --epochs 10 --batch 8 --device 0
..\.venv\Scripts\python.exe evaluate.py --device 0
```

### Faster R-CNN

The same image and YOLO label folders can also train a torchvision Faster R-CNN
model. Its trainer converts the normalized YOLO boxes in memory and shifts each
class ID by one because Faster R-CNN reserves class `0` for background. It does
not copy or alter the dataset.

```powershell
cd src
# An RTX 3050 with 4 GB VRAM: begin with batch 1.
..\.venv\Scripts\python.exe train_faster_rcnn.py --epochs 10 --batch 1 --device cuda
```

The first pretrained run downloads ImageNet backbone weights. If offline, run
with `--weights none`. Checkpoints are written to
`runs/faster_rcnn/best.pth` and `runs/faster_rcnn/last.pth`.
After each epoch it reports validation precision, recall, mAP@50, and mAP@50-90
(the mean AP at IoU thresholds 0.50, 0.55, ..., 0.90).

The evaluator writes `experiments/model_comparison/yolov8_comparison.csv` and
`yolov8_comparison.json`. They include precision, recall, mAP@50,
mAP@50-95, parameter count, weights size, and validation speed. Training
artifacts are stored in `runs/detect/yolov8n`.
The existing `src/runs/detect/train/weights/best.pt` YOLOv8n model is also
detected automatically, so older training work is not changed or overwritten.

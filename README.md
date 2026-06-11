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


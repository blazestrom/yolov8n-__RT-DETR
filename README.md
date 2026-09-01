Dataset
-------
IDD Detection Dataset (official source)

Download separately from:
<[official dataset link](https://insaan.iiit.ac.in/datasets/#idd_detection)>

Dataset is not included in this repository because of size constraints.

Training and evaluation
-----------------------

Use the project CUDA environment to train the YOLOv8n model:

```powershell
cd src
..\.venv\Scripts\python.exe train.py --model yolov8n --epochs 10 --batch 8 --device 0
..\.venv\Scripts\python.exe evaluate.py --device 0
```

Faster R-CNN
------------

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

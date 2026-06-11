from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")

    model.train(
        data="../datasets/idd_detection_yolo/data.yaml",
        epochs=10,
        imgsz=640,
        batch=8,
        workers=4,
        patience=5
    )
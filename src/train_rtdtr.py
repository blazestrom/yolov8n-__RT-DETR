from ultralytics import RTDETR

if __name__ == "__main__":
    model = RTDETR("rtdetr-l.pt")

    model.train(
        data="../datasets/idd_detection_yolo/data.yaml",
        epochs=1,
        imgsz=640,
        batch=2,
        workers=0,
        device=0
    )
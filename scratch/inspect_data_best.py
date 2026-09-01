from ultralytics import YOLO

path = r"C:\Users\piyus\OneDrive\Desktop\mi\Data\best.pt"
try:
    model = YOLO(path)
    print("Successfully loaded via YOLO class!")
    print(f"Task: {model.task}")
    print(f"Classes: {model.names}")
    # Inspect the checkpoint directly using yolo's internal loaded dict
    ckpt = model.ckpt
    if ckpt:
        epochs = ckpt.get("train_args", {}).get("epochs", "unknown")
        actual_epoch = ckpt.get("epoch", -1)
        print(f"Configured Epochs: {epochs} | Actual Epoch: {actual_epoch}")
except Exception as e:
    print(f"Error loading via YOLO: {e}")

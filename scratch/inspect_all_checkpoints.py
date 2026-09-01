import torch
from pathlib import Path
from ultralytics import YOLO

best_files = [
    Path(r"C:\Users\piyus\OneDrive\Desktop\mi\Data\best.pt"),
    Path(r"C:\Users\piyus\OneDrive\Desktop\mi\NegotiateAI/runs/detect/runs/train/negotiateai_v1/weights/best.pt"),
    Path(r"C:\Users\piyus\OneDrive\Desktop\mi\NegotiateAI/src/runs/detect/runs/train/negotiateai_v13/weights/best.pt"),
    Path(r"C:\Users\piyus\OneDrive\Desktop\mi\NegotiateAI/src/runs/detect/runs/train/negotiateai_v22/weights/best.pt"),
    Path(r"C:\Users\piyus\OneDrive\Desktop\mi\NegotiateAI/src/runs/detect/train3/weights/best.pt"),
    Path(r"C:\Users\piyus\OneDrive\Desktop\mi\NegotiateAI/src/runs/detect/train4/weights/best.pt"),
    Path(r"C:\Users\piyus\OneDrive\Desktop\mi\NegotiateAI/src/runs/detect/train5/weights/best.pt"),
    Path(r"C:\Users\piyus\OneDrive\Desktop\mi\best.pt"),
    Path(r"C:\Users\piyus\OneDrive\Desktop\mi\neoai/src/runs/detect/train/weights/best.pt"),
]

for p in best_files:
    if not p.is_file():
        print(f"\n{p} does not exist.")
        continue
        
    print(f"\nInspecting: {p}")
    try:
        # Load as generic torch dict
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        
        # Check if it's YOLO
        if isinstance(ckpt, dict) and "model" in ckpt and hasattr(ckpt["model"], "names"):
            # Ultralytics YOLO checkpoint
            epochs = ckpt.get("train_args", {}).get("epochs", "unknown")
            actual_epoch = ckpt.get("epoch", -1)
            print(f"  Type: YOLO (Ultralytics)")
            print(f"  Configured Epochs: {epochs} | Actual Epoch: {actual_epoch}")
            print(f"  Classes: {list(ckpt['model'].names.values())}")
        elif isinstance(ckpt, dict) and "model_state" in ckpt:
            # Faster R-CNN checkpoint
            epochs = ckpt.get("epoch", "unknown")
            print(f"  Type: Faster R-CNN (torchvision)")
            print(f"  Epoch: {epochs}")
            if "classes" in ckpt:
                print(f"  Classes: {ckpt['classes']}")
        else:
            print(f"  Type: Unknown PyTorch checkpoint")
            print(f"  Keys: {list(ckpt.keys())[:10]}")
    except Exception as e:
        print(f"  Error reading: {e}")

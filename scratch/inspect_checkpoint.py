import torch
from pathlib import Path

weights_path = Path(r"C:\Users\piyus\OneDrive\Desktop\mi\best.pt")
checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)

print("Checkpoint keys:", checkpoint.keys())
if "classes" in checkpoint:
    print("classes:", checkpoint["classes"])
if "class_names" in checkpoint:
    print("class_names:", checkpoint["class_names"])
if "args" in checkpoint:
    print("args:", checkpoint["args"])

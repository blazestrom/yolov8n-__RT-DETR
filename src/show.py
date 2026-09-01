from ultralytics import YOLO

model = YOLO(
    r"C:\Users\piyus\OneDrive\Desktop\mi\neoai\runs\detect\yolov8n\weights\best.pt"
)

model.predict(
    source=r"C:\Users\piyus\OneDrive\Desktop\mi\Data\cow2mp4.mp4",
    conf=0.45,
    save=True,
    show=True,
    line_width=2
)
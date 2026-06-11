from ultralytics import YOLO

model = YOLO(
    r"C:\Users\piyus\OneDrive\Desktop\mi\neoai\src\runs\detect\train\weights\best.pt"
)

model.predict(
    source=r"C:\Users\piyus\OneDrive\Desktop\mi\Data\deshcam1.mp4",
    conf=0.6,
    save=True,
    show=True,
    line_width=2
)
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

DATASET_ROOT = r"C:\Users\piyus\OneDrive\Desktop\mi\IDD_Detection"
OUTPUT_ROOT = r"C:\Users\piyus\OneDrive\Desktop\mi\neoai\datasets\idd_detection_yolo"

CLASS_MAP = {
    "person": 0,
    "rider": 1,
    "car": 2,
    "truck": 3,
    "bus": 4,
    "motorcycle": 5,
    "bicycle": 6,
    "autorickshaw": 7,
    "traffic sign": 8,
    "animal": 9
}

SKIP_CLASSES = {"vehicle fallback"}


def convert_xml(xml_path, txt_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    width = int(root.find("size/width").text)
    height = int(root.find("size/height").text)

    lines = []

    for obj in root.findall("object"):

        cls_name = obj.find("name").text

        if cls_name in SKIP_CLASSES:
            continue

        if cls_name not in CLASS_MAP:
            continue

        cls_id = CLASS_MAP[cls_name]

        box = obj.find("bndbox")

        xmin = float(box.find("xmin").text)
        ymin = float(box.find("ymin").text)
        xmax = float(box.find("xmax").text)
        ymax = float(box.find("ymax").text)

        xc = ((xmin + xmax) / 2) / width
        yc = ((ymin + ymax) / 2) / height

        bw = (xmax - xmin) / width
        bh = (ymax - ymin) / height

        lines.append(
            f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
        )

    with open(txt_path, "w") as f:
        f.write("\n".join(lines))


def process_split(split_name):

    split_file = os.path.join(DATASET_ROOT, f"{split_name}.txt")

    with open(split_file) as f:
        samples = [line.strip() for line in f if line.strip()]
        

    print(f"\nProcessing {split_name}: {len(samples)} samples")

    for idx, sample in enumerate(samples):

        xml_path = os.path.join(
            DATASET_ROOT,
            "Annotations",
            sample + ".xml"
        )

        img_path = os.path.join(
            DATASET_ROOT,
            "JPEGImages",
            sample + ".jpg"
        )

        if not os.path.exists(xml_path):
            continue

        if not os.path.exists(img_path):
            continue

        unique_name = sample.replace("/", "__")

        out_img = os.path.join(
            OUTPUT_ROOT,
            "images",
            split_name,
            unique_name + ".jpg"
        )

        out_lbl = os.path.join(
            OUTPUT_ROOT,
            "labels",
            split_name,
            unique_name + ".txt"
        )

        Path(os.path.dirname(out_img)).mkdir(
            parents=True,
            exist_ok=True
        )

        Path(os.path.dirname(out_lbl)).mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(img_path, out_img)

        convert_xml(xml_path, out_lbl)

        if idx % 1000 == 0:
            print(idx)


process_split("train")
process_split("val")

print("\nDONE")
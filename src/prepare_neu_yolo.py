import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from tqdm import tqdm


CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def parse_annotation(xml_path: Path) -> tuple[str, int, int, list[str]]:
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename")
    size = root.find("size")
    if filename is None or size is None:
        raise ValueError(f"Invalid annotation: {xml_path}")

    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    labels = []

    for obj in root.findall("object"):
        class_name = obj.findtext("name")
        if class_name not in CLASSES:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue

        xmin = float(box.findtext("xmin", "0"))
        ymin = float(box.findtext("ymin", "0"))
        xmax = float(box.findtext("xmax", "0"))
        ymax = float(box.findtext("ymax", "0"))

        xmin = max(0.0, min(xmin, width))
        xmax = max(0.0, min(xmax, width))
        ymin = max(0.0, min(ymin, height))
        ymax = max(0.0, min(ymax, height))
        if xmax <= xmin or ymax <= ymin:
            continue

        x_center = ((xmin + xmax) / 2) / width
        y_center = ((ymin + ymax) / 2) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height
        class_id = CLASSES.index(class_name)
        labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")

    return filename, width, height, labels


def find_image(images_root: Path, filename: str) -> Path:
    matches = list(images_root.rglob(filename))
    if not matches and Path(filename).suffix == "":
        matches = [p for p in images_root.rglob("*") if p.is_file() and p.stem == filename]
    if not matches:
        raise FileNotFoundError(f"Image not found for {filename} under {images_root}")
    if len(matches) > 1:
        raise ValueError(f"Multiple images found for {filename}: {matches}")
    return matches[0]


def convert_split(source_root: Path, output_root: Path, source_split: str, target_split: str) -> tuple[int, int]:
    annotations_root = source_root / source_split / "annotations"
    images_root = source_root / source_split / "images"
    output_images = output_root / "images" / target_split
    output_labels = output_root / "labels" / target_split
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    image_count = 0
    object_count = 0
    missing_count = 0
    for xml_path in tqdm(sorted(annotations_root.rglob("*.xml")), desc=f"convert {source_split}"):
        filename, _, _, labels = parse_annotation(xml_path)
        try:
            image_path = find_image(images_root, filename)
        except FileNotFoundError:
            missing_count += 1
            continue

        target_image = output_images / image_path.name
        target_label = output_labels / f"{image_path.stem}.txt"
        shutil.copy2(image_path, target_image)
        target_label.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
        image_count += 1
        object_count += len(labels)

    if missing_count:
        print(f"Skipped {missing_count} annotations without matching images in {source_split}.")
    return image_count, object_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Path to the NEU-DET directory.")
    parser.add_argument("--output", default="data/neu_yolo")
    args = parser.parse_args()

    source_root = Path(args.source)
    output_root = Path(args.output)
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    train_images, train_objects = convert_split(source_root, output_root, "train", "train")
    val_images, val_objects = convert_split(source_root, output_root, "validation", "val")

    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": CLASSES,
    }
    (output_root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    print(
        f"Converted NEU-DET to {output_root}: "
        f"{train_images} train images/{train_objects} boxes, "
        f"{val_images} val images/{val_objects} boxes"
    )


if __name__ == "__main__":
    main()

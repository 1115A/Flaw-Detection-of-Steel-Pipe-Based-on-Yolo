import argparse
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def make_base_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.normal(loc=145, scale=18, size=(h, w)).astype(np.float32)
    x = np.linspace(0, 2 * math.pi, w, dtype=np.float32)
    y = np.linspace(0, 2 * math.pi, h, dtype=np.float32)
    band = 9 * np.sin(3.5 * x)[None, :] + 5 * np.cos(2.0 * y)[:, None]
    base += band
    base = cv2.GaussianBlur(base, (5, 5), 0)
    return np.clip(base, 0, 255).astype(np.uint8)


def draw_defect(img: np.ndarray, class_name: str, box: tuple[int, int, int, int], rng: np.random.Generator) -> None:
    x1, y1, x2, y2 = box
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return

    roi = img[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    if class_name == "crazing":
        for _ in range(rng.integers(4, 9)):
            pts = []
            px = int(rng.integers(0, max(1, rw)))
            py = int(rng.integers(0, max(1, rh)))
            for _ in range(rng.integers(3, 7)):
                px = int(np.clip(px + rng.normal(0, rw * 0.12), 0, rw - 1))
                py = int(np.clip(py + rng.normal(0, rh * 0.12), 0, rh - 1))
                pts.append((px, py))
            if len(pts) >= 2:
                cv2.polylines(roi, [np.array(pts, dtype=np.int32)], False, int(rng.integers(35, 80)), 1)

    elif class_name == "inclusion":
        for _ in range(rng.integers(2, 5)):
            cx = int(rng.integers(0, max(1, rw)))
            cy = int(rng.integers(0, max(1, rh)))
            ax = max(2, int(rng.integers(max(3, rw // 10), max(4, rw // 3))))
            ay = max(1, int(rng.integers(max(2, rh // 20), max(3, rh // 6))))
            cv2.ellipse(roi, (cx, cy), (ax, ay), float(rng.integers(0, 180)), 0, 360, int(rng.integers(25, 75)), -1)

    elif class_name == "patches":
        mask = np.zeros((rh, rw), dtype=np.uint8)
        points = np.array(
            [(int(rng.integers(0, rw)), int(rng.integers(0, rh))) for _ in range(rng.integers(5, 9))],
            dtype=np.int32,
        )
        hull = cv2.convexHull(points)
        cv2.fillConvexPoly(mask, hull, 255)
        patch_value = int(rng.integers(180, 230))
        roi[mask > 0] = cv2.addWeighted(roi, 0.35, np.full_like(roi, patch_value), 0.65, 0)[mask > 0]

    elif class_name == "pitted_surface":
        for _ in range(rng.integers(12, 26)):
            cx = int(rng.integers(0, max(1, rw)))
            cy = int(rng.integers(0, max(1, rh)))
            radius = int(rng.integers(1, max(2, min(rw, rh) // 8)))
            cv2.circle(roi, (cx, cy), radius, int(rng.integers(25, 95)), -1)

    elif class_name == "rolled-in_scale":
        for _ in range(rng.integers(3, 7)):
            y = int(rng.integers(0, max(1, rh)))
            thickness = int(rng.integers(2, max(3, rh // 12)))
            color = int(rng.integers(35, 105))
            cv2.line(roi, (0, y), (rw - 1, int(np.clip(y + rng.normal(0, 6), 0, rh - 1))), color, thickness)

    elif class_name == "scratches":
        for _ in range(rng.integers(1, 4)):
            y = int(rng.integers(0, max(1, rh)))
            x_start = int(rng.integers(0, max(1, rw // 4)))
            x_end = int(rng.integers(max(1, rw // 2), max(2, rw)))
            cv2.line(roi, (x_start, y), (x_end, int(np.clip(y + rng.normal(0, 5), 0, rh - 1))), int(rng.integers(20, 70)), 1)

    img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (3, 3), 0)


def yolo_line(class_id: int, box: tuple[int, int, int, int], w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    xc = ((x1 + x2) / 2) / w
    yc = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True, help="CSV with NEU-style boxes")
    parser.add_argument("--output", default="data/synthetic_neu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.output)
    if out.exists():
        shutil.rmtree(out)
    for split in ["train", "val"]:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.annotations)
    df["image_stem"] = df["file_name"].str.replace(".xml", "", regex=False)
    rng = np.random.default_rng(args.seed)

    image_count = 0
    for (split, stem), group in df.groupby(["subset", "image_stem"]):
        split = "val" if split.lower().startswith("val") else "train"
        width = int(group["width"].iloc[0])
        height = int(group["height"].iloc[0])
        class_name = str(group["class_name"].iloc[0])

        img = make_base_texture(height, width, rng)
        labels = []
        for _, row in group.iterrows():
            box = (int(row["xmin"]), int(row["ymin"]), int(row["xmax"]), int(row["ymax"]))
            draw_defect(img, class_name, box, rng)
            labels.append(yolo_line(CLASS_TO_ID[class_name], box, width, height))

        image_name = f"{stem}.jpg"
        cv2.imwrite(str(out / "images" / split / image_name), img)
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
        image_count += 1

    yaml_data = {
        "path": str(out.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(CLASS_NAMES)},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    print(f"Generated {image_count} images under {out}")


if __name__ == "__main__":
    main()


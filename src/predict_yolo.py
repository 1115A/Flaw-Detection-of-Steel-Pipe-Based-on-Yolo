import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="steel_defect_samples")
    args = parser.parse_args()

    source = Path(args.source)
    if source.is_dir():
        files = []
        for pattern in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
            files.extend(sorted(source.glob(pattern)))
        source_arg = [str(p) for p in files[: args.limit]]
    else:
        source_arg = str(source)

    model = YOLO(args.weights)
    model.predict(
        source=source_arg,
        imgsz=args.imgsz,
        conf=args.conf,
        save=True,
        save_txt=True,
        save_conf=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()


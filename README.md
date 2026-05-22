# Industrial Surface Defect Detection with YOLOv8

This project builds an end-to-end surface defect detection prototype:

- download and convert the NEU-DET steel surface defect dataset
- train YOLOv8 detectors on six defect classes
- evaluate precision, recall, mAP50, and mAP50-95
- run batch inference and save visualized predictions
- launch a Streamlit demo for visual inspection

The current best checkpoint is trained on real NEU-DET images converted from VOC
XML annotations to YOLO format.

## Current Result

Model: `YOLOv8s`, image size `640`, 100 epochs, RTX 5060 Ti 16GB.

| Metric | Value |
| --- | ---: |
| Precision | 0.679 |
| Recall | 0.692 |
| mAP50 | 0.751 |
| mAP50-95 | 0.396 |
| Inference speed | about 4.1 ms/image |

Best weights:

```text
runs/detect/runs/train/neu_yolov8s_real_640/weights/best.pt
```

## Environment

```powershell
conda activate steel-defect-yolo
```

## Quick Start

```powershell
python src/prepare_neu_yolo.py --source "C:/Users/29833/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET" --output data/neu_yolo
python src/train_yolo.py --data data/neu_yolo/data.yaml --model yolov8s.pt --epochs 100 --imgsz 640 --batch 32 --device 0 --name neu_yolov8s_real_640
python src/evaluate_yolo.py --weights runs/detect/runs/train/neu_yolov8s_real_640/weights/best.pt --data data/neu_yolo/data.yaml --imgsz 640 --device 0
python src/predict_yolo.py --weights runs/detect/runs/train/neu_yolov8s_real_640/weights/best.pt --source data/neu_yolo/images/val --imgsz 640 --limit 18 --name neu_real_samples
streamlit run app/streamlit_app.py --server.port 8502
```

The synthetic generator is kept in `src/generate_synthetic_neu.py` for quick
offline smoke tests, but resume metrics should use the real NEU-DET run above.

## Classes

The six NEU-DET defect classes are:

- crazing
- inclusion
- patches
- pitted_surface
- rolled-in_scale
- scratches

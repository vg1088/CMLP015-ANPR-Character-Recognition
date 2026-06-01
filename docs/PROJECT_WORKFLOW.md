# ANPR Project Workflow

## Overview

This project implements Automatic Number Plate Recognition in two stages:

1. **Detection** – Locate license plates with YOLOv8 (Ultralytics).
2. **Recognition** – Read alphanumeric characters with Tesseract OCR on cropped plate regions.

## Milestone mapping

| Milestone | Module(s) | Deliverable |
|-----------|-----------|-------------|
| 1 – Setup | `download_data.py`, `data/` | Dataset in `data/images` and `data/annotations` |
| 2 – Preprocessing | `preprocessing.py`, `dataset.py` | YOLO splits in `data/processed/yolo/` |
| 3 – Training | `training.py`, `detection_model.py`, `ocr_model.py` | Weights in `models/detection/` |
| 4 – Evaluation | `evaluation.py` | Reports in `results/evaluation/` |

## Data flow

```mermaid
flowchart LR
    A[Kaggle Dataset] --> B[data/images + annotations]
    B --> C[preprocessing.py]
    C --> D[YOLO train/val]
    D --> E[training.py YOLOv8]
    E --> F[models/detection/best.pt]
    F --> G[Plate crops]
    G --> H[ocr_model.py Tesseract]
    H --> I[results/predictions]
    E --> J[evaluation.py]
    J --> K[results/evaluation]
```

## Annotation format

The Kaggle dataset uses **PASCAL VOC** XML files with `bndbox` coordinates (`xmin`, `ymin`, `xmax`, `ymax`). Preprocessing converts these to **YOLO** normalized labels for training.

## Metrics

- **Detection:** Precision, Recall, F1-Score, mAP (via YOLO validation)
- **OCR:** Predictions saved for review (dataset does not include ground-truth plate text)

## Extension points

- Replace Tesseract with CRNN for higher OCR accuracy
- Add real-time video inference in `main.py predict`
- Support multi-country plate formats via OCR whitelist config in `src/config.py`

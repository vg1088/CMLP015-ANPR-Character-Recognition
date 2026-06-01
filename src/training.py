"""Training orchestration for plate detection and OCR pipeline."""

from __future__ import annotations

from pathlib import Path

from src.config import (
    DETECTION_BATCH_SIZE,
    DETECTION_EPOCHS,
    DETECTION_IMAGE_SIZE,
    LOGS_DIR,
    MODELS_DIR,
    YOLO_BASE_MODEL,
    YOLO_DATASET_DIR,
)
from src.detection_model import PlateDetector
from src.preprocessing import create_yolo_data_yaml, preprocess_dataset
from src.utils import setup_logging

logger = setup_logging("training")


def train_detection_model(
    epochs: int | None = None,
    imgsz: int | None = None,
    batch: int | None = None,
    skip_preprocess: bool = False,
) -> Path:
    """
    Train the YOLO license plate detector.

    Preprocesses raw VOC data into YOLO format unless skip_preprocess is True.
    """
    epochs = epochs or DETECTION_EPOCHS
    imgsz = imgsz or DETECTION_IMAGE_SIZE
    batch = batch or DETECTION_BATCH_SIZE

    if skip_preprocess:
        data_yaml = create_yolo_data_yaml()
    else:
        data_yaml = preprocess_dataset(run_eda=True)

    detector = PlateDetector(weights_path=Path(YOLO_BASE_MODEL))
    weights = detector.train(
        data_yaml=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project_dir=MODELS_DIR,
        name="detection_runs",
    )
    logger.info("Training complete. Best weights: %s", weights)
    return weights


def train_pipeline(
    epochs: int | None = None,
    imgsz: int | None = None,
    batch: int | None = None,
) -> dict[str, Path]:
    """
    Full training pipeline.

    OCR uses Tesseract (no separate neural training); detection is YOLO-based.
    """
    detection_weights = train_detection_model(
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        skip_preprocess=False,
    )
    logger.info(
        "OCR uses pretrained Tesseract. Plate crops are preprocessed in src/ocr_model.py."
    )
    return {
        "detection_weights": detection_weights,
        "data_yaml": YOLO_DATASET_DIR / "data.yaml",
        "logs_dir": LOGS_DIR,
    }

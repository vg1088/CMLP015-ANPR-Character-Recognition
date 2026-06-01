"""Central configuration for paths, hyperparameters, and runtime settings."""

from pathlib import Path

# Project root (repository root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories (Kaggle dataset: images + PASCAL VOC annotations)
DATA_DIR = PROJECT_ROOT / "data"
RAW_IMAGES_DIR = DATA_DIR / "images"
RAW_ANNOTATIONS_DIR = DATA_DIR / "annotations"
PROCESSED_DIR = DATA_DIR / "processed"
YOLO_DATASET_DIR = PROCESSED_DIR / "yolo"
TRAIN_IMAGES_DIR = YOLO_DATASET_DIR / "images" / "train"
VAL_IMAGES_DIR = YOLO_DATASET_DIR / "images" / "val"
TRAIN_LABELS_DIR = YOLO_DATASET_DIR / "labels" / "train"
VAL_LABELS_DIR = YOLO_DATASET_DIR / "labels" / "val"

# Model checkpoints
MODELS_DIR = PROJECT_ROOT / "models"
DETECTION_WEIGHTS_DIR = MODELS_DIR / "detection"
OCR_WEIGHTS_DIR = MODELS_DIR / "ocr"
DETECTION_BEST_WEIGHTS = DETECTION_WEIGHTS_DIR / "best.pt"
DETECTION_LAST_WEIGHTS = DETECTION_WEIGHTS_DIR / "last.pt"

# Results and artifacts
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EVALUATION_DIR = RESULTS_DIR / "evaluation"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
LOGS_DIR = RESULTS_DIR / "logs"

# Kaggle dataset identifier
KAGGLE_DATASET = "andrewmvd/car-plate-detection"

# Detection (YOLO) settings
DETECTION_CLASS_NAME = "license_plate"
DETECTION_CLASS_ID = 0
YOLO_BASE_MODEL = "yolov8n.pt"
TRAIN_VAL_SPLIT = 0.8
RANDOM_SEED = 42
DETECTION_EPOCHS = 50
DETECTION_IMAGE_SIZE = 640
DETECTION_BATCH_SIZE = 8
DETECTION_CONFIDENCE = 0.25
DETECTION_IOU = 0.45

# OCR settings
OCR_LANG = "eng"
OCR_CONFIG = (
    "--oem 3 --psm 7 -c tessedit_char_whitelist="
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)

# Supported pipeline stages
PIPELINE_STAGES = (
    "download",
    "preprocess",
    "train",
    "evaluate",
    "predict",
    "all",
)


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for path in (
        DATA_DIR,
        RAW_IMAGES_DIR,
        RAW_ANNOTATIONS_DIR,
        PROCESSED_DIR,
        YOLO_DATASET_DIR,
        TRAIN_IMAGES_DIR,
        VAL_IMAGES_DIR,
        TRAIN_LABELS_DIR,
        VAL_LABELS_DIR,
        MODELS_DIR,
        DETECTION_WEIGHTS_DIR,
        OCR_WEIGHTS_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
        EVALUATION_DIR,
        PREDICTIONS_DIR,
        LOGS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)

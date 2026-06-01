"""Dataset helpers for loading images and plate crops."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.config import RAW_IMAGES_DIR, VAL_IMAGES_DIR
from src.preprocessing import find_image_for_annotation


def list_raw_images() -> list[Path]:
    """Return all raw dataset images."""
    images: list[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images.extend(RAW_IMAGES_DIR.glob(ext))
    return sorted(images)


def list_validation_images() -> list[Path]:
    """Return processed validation images."""
    images: list[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images.extend(VAL_IMAGES_DIR.glob(ext))
    return sorted(images)


def load_image_bgr(path: Path) -> np.ndarray:
    """Load an image in BGR format."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image


def crop_region(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop image using (xmin, ymin, xmax, ymax) with boundary clipping."""
    h, w = image.shape[:2]
    xmin, ymin, xmax, ymax = box
    xmin = max(0, min(xmin, w - 1))
    xmax = max(0, min(xmax, w))
    ymin = max(0, min(ymin, h - 1))
    ymax = max(0, min(ymax, h))
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("Invalid crop coordinates")
    return image[ymin:ymax, xmin:xmax]


def preprocess_plate_for_ocr(plate_bgr: np.ndarray, width: int = 200, height: int = 50) -> np.ndarray:
    """Resize and enhance a plate crop for OCR."""
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    resized = cv2.resize(gray, (width, height))
    normalized = cv2.normalize(resized, None, 0, 255, cv2.NORM_MINMAX)
    _, binary = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def resolve_image_path(filename: str) -> Path | None:
    """Resolve an image by filename across raw and validation folders."""
    for folder in (RAW_IMAGES_DIR, VAL_IMAGES_DIR):
        candidate = folder / filename
        if candidate.exists():
            return candidate
    stem = Path(filename).stem
    return find_image_for_annotation(stem)

"""Character recognition on license plate crops using Tesseract OCR."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytesseract

from src.config import OCR_CONFIG, OCR_LANG
from src.dataset import preprocess_plate_for_ocr
from src.utils import normalize_plate_text, setup_logging

logger = setup_logging("ocr")


class PlateOCR:
    """OCR engine for alphanumeric license plate text."""

    def __init__(self, lang: str = OCR_LANG, config: str = OCR_CONFIG) -> None:
        self.lang = lang
        self.config = config
        self._verify_tesseract()

    def _verify_tesseract(self) -> None:
        try:
            version = pytesseract.get_tesseract_version()
            logger.info("Tesseract version: %s", version)
        except EnvironmentError as exc:
            logger.warning(
                "Tesseract not found on PATH: %s. Install tesseract-ocr system package.",
                exc,
            )

    def recognize(self, plate_bgr: np.ndarray) -> str:
        """Recognize text from a plate crop (BGR image)."""
        processed = preprocess_plate_for_ocr(plate_bgr)
        text = pytesseract.image_to_string(
            processed,
            lang=self.lang,
            config=self.config,
        )
        return normalize_plate_text(text)

    def recognize_with_confidence(self, plate_bgr: np.ndarray) -> tuple[str, float]:
        """Return recognized text and mean character confidence when available."""
        processed = preprocess_plate_for_ocr(plate_bgr)
        data = pytesseract.image_to_data(
            processed,
            lang=self.lang,
            config=self.config,
            output_type=pytesseract.Output.DICT,
        )
        chars: list[str] = []
        confidences: list[float] = []
        for char, conf in zip(data["text"], data["conf"]):
            if not char or not char.strip():
                continue
            try:
                conf_value = float(conf)
            except ValueError:
                continue
            if conf_value < 0:
                continue
            chars.append(char.strip())
            confidences.append(conf_value)

        text = normalize_plate_text("".join(chars))
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        return text, mean_conf

    def recognize_from_path(self, plate_path: Path) -> str:
        """Recognize text from a saved plate image."""
        image = cv2.imread(str(plate_path))
        if image is None:
            raise ValueError(f"Cannot read plate image: {plate_path}")
        return self.recognize(image)

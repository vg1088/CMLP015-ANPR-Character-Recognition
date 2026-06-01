"""License plate detection using YOLO (Ultralytics)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.config import (
    DETECTION_BEST_WEIGHTS,
    DETECTION_CONFIDENCE,
    DETECTION_IOU,
    DETECTION_LAST_WEIGHTS,
    DETECTION_WEIGHTS_DIR,
    YOLO_BASE_MODEL,
)
from src.utils import setup_logging

logger = setup_logging("detection")


class PlateDetector:
    """Wrapper around a YOLO model for license plate detection."""

    def __init__(self, weights_path: Path | None = None) -> None:
        self.weights_path = weights_path or self._resolve_weights()
        self.model = None
        self._load_model()

    def _resolve_weights(self) -> Path:
        if DETECTION_BEST_WEIGHTS.exists():
            return DETECTION_BEST_WEIGHTS
        if DETECTION_LAST_WEIGHTS.exists():
            return DETECTION_LAST_WEIGHTS
        logger.warning(
            "No trained weights found; using base model %s for inference.",
            YOLO_BASE_MODEL,
        )
        return Path(YOLO_BASE_MODEL)

    def _load_model(self) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(self.weights_path))
        logger.info("Loaded detection model from %s", self.weights_path)

    def train(
        self,
        data_yaml: Path,
        epochs: int,
        imgsz: int,
        batch: int,
        project_dir: Path,
        name: str = "plate_detector",
    ) -> Path:
        """Train YOLO on the prepared dataset."""
        DETECTION_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        results = self.model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            project=str(project_dir),
            name=name,
            exist_ok=True,
            pretrained=True,
            verbose=True,
        )

        run_dir = Path(results.save_dir)
        best_src = run_dir / "weights" / "best.pt"
        last_src = run_dir / "weights" / "last.pt"

        if best_src.exists():
            shutil_copy(best_src, DETECTION_BEST_WEIGHTS)
        if last_src.exists():
            shutil_copy(last_src, DETECTION_LAST_WEIGHTS)

        self.weights_path = DETECTION_BEST_WEIGHTS if DETECTION_BEST_WEIGHTS.exists() else last_src
        self._load_model()
        return self.weights_path

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: float = DETECTION_CONFIDENCE,
        iou: float = DETECTION_IOU,
    ) -> list[tuple[int, int, int, int, float]]:
        """
        Run detection on a BGR image.

        Returns list of (xmin, ymin, xmax, ymax, confidence).
        """
        results = self.model.predict(
            source=image_bgr,
            conf=conf,
            iou=iou,
            verbose=False,
        )
        boxes: list[tuple[int, int, int, int, float]] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                xyxy = box.xyxy.cpu().numpy().astype(int)[0]
                score = float(box.conf.cpu().numpy()[0])
                boxes.append((int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]), score))
        return boxes

    def detect_from_path(self, image_path: Path, **kwargs) -> list[tuple[int, int, int, int, float]]:
        """Detect plates in an image file."""
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read {image_path}")
        return self.detect(image, **kwargs)

    def draw_detections(
        self,
        image_bgr: np.ndarray,
        boxes: list[tuple[int, int, int, int, float]],
    ) -> np.ndarray:
        """Draw bounding boxes on a copy of the image."""
        output = image_bgr.copy()
        for xmin, ymin, xmax, ymax, score in boxes:
            cv2.rectangle(output, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            cv2.putText(
                output,
                f"{score:.2f}",
                (xmin, max(ymin - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        return output


def shutil_copy(src: Path, dst: Path) -> None:
    """Copy trained weights to the models directory."""
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    logger.info("Saved weights to %s", dst)

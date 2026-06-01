#!/usr/bin/env python3
"""
Main entry point for the ANPR Character Recognition project.

Run stages: download, preprocess, train, evaluate, predict, or all.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when executed as a script
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PIPELINE_STAGES, ensure_directories
from src.download_data import download_dataset
from src.evaluation import evaluate_full_pipeline, run_anpr_on_image
from src.preprocessing import preprocess_dataset
from src.training import train_pipeline
from src.utils import setup_logging

logger = setup_logging("main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ANPR Character Recognition – license plate detection and OCR",
    )
    parser.add_argument(
        "stage",
        choices=PIPELINE_STAGES,
        help="Pipeline stage to execute",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download dataset even if data/ already exists",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override YOLO training epochs",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="Override training batch size",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Override YOLO input image size",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Image path for predict stage",
    )
    parser.add_argument(
        "--max-eval-images",
        type=int,
        default=50,
        help="Maximum images for evaluation stage",
    )
    return parser.parse_args()


def run_download(force: bool = False) -> None:
    download_dataset(force=force)


def run_preprocess() -> None:
    preprocess_dataset(run_eda=True)


def run_train(epochs: int | None, batch: int | None, imgsz: int | None) -> None:
    train_pipeline(epochs=epochs, batch=batch, imgsz=imgsz)


def run_evaluate(max_images: int) -> None:
    evaluate_full_pipeline(max_images=max_images)


def run_predict(image_path: Path) -> None:
    from src.config import PREDICTIONS_DIR
    from src.detection_model import PlateDetector
    from src.ocr_model import PlateOCR

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    detector = PlateDetector()
    ocr = PlateOCR()
    result = run_anpr_on_image(detector, ocr, image_path, save_dir=PREDICTIONS_DIR)
    logger.info("Prediction: %s", result)


def main() -> int:
    args = parse_args()
    ensure_directories()

    try:
        if args.stage == "download":
            run_download(force=args.force_download)
        elif args.stage == "preprocess":
            run_preprocess()
        elif args.stage == "train":
            run_train(args.epochs, args.batch, args.imgsz)
        elif args.stage == "evaluate":
            run_evaluate(args.max_eval_images)
        elif args.stage == "predict":
            if args.image is None:
                logger.error("predict stage requires --image PATH")
                return 1
            run_predict(args.image)
        elif args.stage == "all":
            run_download(force=args.force_download)
            run_preprocess()
            run_train(args.epochs, args.batch, args.imgsz)
            run_evaluate(args.max_eval_images)
        else:
            logger.error("Unknown stage: %s", args.stage)
            return 1
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        return 1

    logger.info("Stage '%s' completed successfully.", args.stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Model evaluation: detection metrics, OCR accuracy, and visualizations."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import EVALUATION_DIR, FIGURES_DIR, PREDICTIONS_DIR, YOLO_DATASET_DIR
from src.dataset import crop_region, list_validation_images, load_image_bgr
from src.detection_model import PlateDetector
from src.ocr_model import PlateOCR
from src.preprocessing import find_image_for_annotation, parse_voc_annotation
from src.utils import normalize_plate_text, save_json, setup_logging

logger = setup_logging("evaluation")


def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Intersection over union for two axis-aligned boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def _match_detections(
    ground_truth: list[tuple[int, int, int, int]],
    predictions: list[tuple[int, int, int, int, float]],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int]:
    """Return (true_positives, false_positives, false_negatives) at IoU threshold."""
    gt_matched = [False] * len(ground_truth)
    tp = 0
    fp = 0

    pred_boxes = [(p[0], p[1], p[2], p[3]) for p in predictions]
    for pred in pred_boxes:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(ground_truth):
            if gt_matched[idx]:
                continue
            iou = _iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_iou >= iou_threshold and best_idx >= 0:
            gt_matched[best_idx] = True
            tp += 1
        else:
            fp += 1

    fn = gt_matched.count(False)
    return tp, fp, fn


def _precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1_score": f1}


def evaluate_detection(
    detector: PlateDetector,
    image_paths: list[Path],
    annotations_dir: Path | None = None,
    iou_threshold: float = 0.5,
) -> dict:
    """Evaluate detection on images with VOC ground truth when available."""
    from src.config import RAW_ANNOTATIONS_DIR

    annotations_dir = annotations_dir or RAW_ANNOTATIONS_DIR
    total_tp = total_fp = total_fn = 0
    per_image: list[dict] = []

    for image_path in image_paths:
        stem = image_path.stem
        xml_path = annotations_dir / f"{stem}.xml"
        if not xml_path.exists():
            continue

        _, _, _, gt_boxes = parse_voc_annotation(xml_path)
        gt = [(b.xmin, b.ymin, b.xmax, b.ymax) for b in gt_boxes]
        preds = detector.detect_from_path(image_path)
        tp, fp, fn = _match_detections(gt, preds, iou_threshold=iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        per_image.append(
            {
                "image": image_path.name,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "num_gt": len(gt),
                "num_pred": len(preds),
            }
        )

    metrics = _precision_recall_f1(total_tp, total_fp, total_fn)
    metrics.update(
        {
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "iou_threshold": iou_threshold,
            "images_evaluated": len(per_image),
        }
    )
    return {"metrics": metrics, "per_image": per_image}


def evaluate_yolo_validation(detector: PlateDetector) -> dict:
    """Run Ultralytics validation on the YOLO val split."""
    data_yaml = YOLO_DATASET_DIR / "data.yaml"
    if not data_yaml.exists():
        logger.warning("YOLO data.yaml missing; skipping native YOLO validation.")
        return {}

    metrics = detector.model.val(data=str(data_yaml), verbose=False)
    results = {}
    if hasattr(metrics, "results_dict"):
        results = dict(metrics.results_dict)
    elif hasattr(metrics, "box"):
        results = {
            "map50": float(getattr(metrics.box, "map50", 0)),
            "map50_95": float(getattr(metrics.box, "map", 0)),
            "precision": float(getattr(metrics.box, "mp", 0)),
            "recall": float(getattr(metrics.box, "mr", 0)),
        }
    return results


def run_anpr_on_image(
    detector: PlateDetector,
    ocr: PlateOCR,
    image_path: Path,
    save_dir: Path | None = None,
) -> dict:
    """Detect plate, run OCR, optionally save visualization."""
    image = load_image_bgr(image_path)
    boxes = detector.detect(image)
    plates: list[dict] = []

    for idx, (xmin, ymin, xmax, ymax, score) in enumerate(boxes):
        crop = crop_region(image, (xmin, ymin, xmax, ymax))
        text, conf = ocr.recognize_with_confidence(crop)
        plates.append(
            {
                "box": [xmin, ymin, xmax, ymax],
                "detection_confidence": score,
                "text": text,
                "ocr_confidence": conf,
            }
        )

    result = {"image": image_path.name, "plates": plates}
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        vis = detector.draw_detections(image, boxes)
        y_offset = 20
        for plate in plates:
            label = plate["text"] or "?"
            cv2.putText(
                vis,
                label,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            y_offset += 28
        out_path = save_dir / f"pred_{image_path.name}"
        cv2.imwrite(str(out_path), vis)
        result["visualization"] = str(out_path)

    return result


def evaluate_full_pipeline(
    max_images: int | None = 20,
    iou_threshold: float = 0.5,
) -> dict:
    """Evaluate detection and OCR; save metrics and sample visualizations."""
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    val_images = list_validation_images()
    if not val_images:
        from src.dataset import list_raw_images

        val_images = list_raw_images()

    if max_images:
        val_images = val_images[:max_images]

    detector = PlateDetector()
    ocr = PlateOCR()

    detection_eval = evaluate_detection(
        detector, val_images, iou_threshold=iou_threshold
    )
    yolo_metrics = evaluate_yolo_validation(detector)

    predictions: list[dict] = []
    for image_path in val_images:
        predictions.append(
            run_anpr_on_image(detector, ocr, image_path, save_dir=PREDICTIONS_DIR)
        )

    report = {
        "detection": detection_eval["metrics"],
        "yolo_validation": yolo_metrics,
        "predictions_sample": predictions,
        "character_recognition_note": (
            "Ground-truth plate text is not in the Kaggle detection dataset. "
            "OCR outputs are saved for manual review in results/predictions/."
        ),
    }

    metrics_path = EVALUATION_DIR / "evaluation_metrics.json"
    save_json(report, metrics_path)
    pd.DataFrame(detection_eval["per_image"]).to_csv(
        EVALUATION_DIR / "detection_per_image.csv",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "image": p["image"],
                "text": plate.get("text", ""),
                "detection_confidence": plate.get("detection_confidence"),
                "ocr_confidence": plate.get("ocr_confidence"),
            }
            for p in predictions
            for plate in p.get("plates", [{}])
        ]
    ).to_csv(EVALUATION_DIR / "ocr_predictions.csv", index=False)

    _plot_detection_metrics(detection_eval["metrics"])
    logger.info("Evaluation saved to %s", EVALUATION_DIR)
    return report


def _plot_detection_metrics(metrics: dict) -> None:
    """Bar chart of precision, recall, and F1."""
    labels = ["Precision", "Recall", "F1-Score"]
    values = [metrics.get("precision", 0), metrics.get("recall", 0), metrics.get("f1_score", 0)]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("License Plate Detection Metrics")
    for idx, val in enumerate(values):
        ax.text(idx, val + 0.02, f"{val:.3f}", ha="center")
    plt.tight_layout()
    out = FIGURES_DIR / "detection_metrics.png"
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("Saved metrics chart to %s", out)

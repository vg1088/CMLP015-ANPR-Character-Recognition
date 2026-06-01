"""Data preprocessing: VOC parsing, YOLO conversion, augmentation, and EDA."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DETECTION_CLASS_ID,
    FIGURES_DIR,
    PROCESSED_DIR,
    RAW_ANNOTATIONS_DIR,
    RAW_IMAGES_DIR,
    RANDOM_SEED,
    TRAIN_IMAGES_DIR,
    TRAIN_LABELS_DIR,
    TRAIN_VAL_SPLIT,
    VAL_IMAGES_DIR,
    VAL_LABELS_DIR,
    YOLO_DATASET_DIR,
)
from src.download_data import dataset_is_ready
from src.utils import set_random_seed, setup_logging

logger = setup_logging("preprocess")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates."""

    xmin: int
    ymin: int
    xmax: int
    ymax: int

    def to_yolo(self, image_width: int, image_height: int) -> tuple[float, float, float, float]:
        """Convert to normalized YOLO format (x_center, y_center, width, height)."""
        width = max(self.xmax - self.xmin, 1)
        height = max(self.ymax - self.ymin, 1)
        x_center = self.xmin + width / 2
        y_center = self.ymin + height / 2
        return (
            x_center / image_width,
            y_center / image_height,
            width / image_width,
            height / image_height,
        )


def find_image_for_annotation(stem: str) -> Path | None:
    """Locate the image file matching an annotation stem."""
    for ext in IMAGE_EXTENSIONS:
        candidate = RAW_IMAGES_DIR / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def parse_voc_annotation(xml_path: Path) -> tuple[str, int, int, list[BoundingBox]]:
    """Parse a PASCAL VOC XML annotation file."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.findtext("filename") or xml_path.stem
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing size in {xml_path}")

    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    boxes: list[BoundingBox] = []

    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        boxes.append(
            BoundingBox(
                xmin=int(float(bbox.findtext("xmin", "0"))),
                ymin=int(float(bbox.findtext("ymin", "0"))),
                xmax=int(float(bbox.findtext("xmax", "0"))),
                ymax=int(float(bbox.findtext("ymax", "0"))),
            )
        )

    return filename, width, height, boxes


def build_annotation_dataframe() -> pd.DataFrame:
    """Build a summary table of images and bounding boxes for EDA."""
    records: list[dict] = []
    for xml_path in sorted(RAW_ANNOTATIONS_DIR.glob("*.xml")):
        stem = xml_path.stem
        image_path = find_image_for_annotation(stem)
        if image_path is None:
        if image_path.name not in name_sets["train"] and image_path.name not in name_sets["val"]:
            continue
            logger.warning("Missing image for annotation %s", xml_path.name)
            continue

        try:
            _, width, height, boxes = parse_voc_annotation(xml_path)
        except (ET.ParseError, ValueError) as exc:
            logger.warning("Skipping corrupt annotation %s: %s", xml_path.name, exc)
            continue

        if not boxes:
            logger.warning("No objects in %s", xml_path.name)
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            logger.warning("Corrupt or unreadable image: %s", image_path.name)
            continue

        actual_h, actual_w = image.shape[:2]
        for box in boxes:
            records.append(
                {
                    "image": image_path.name,
                    "width": actual_w,
                    "height": actual_h,
                    "xmin": box.xmin,
                    "ymin": box.ymin,
                    "xmax": box.xmax,
                    "ymax": box.ymax,
                    "box_width": box.xmax - box.xmin,
                    "box_height": box.ymax - box.ymin,
                }
            )

    return pd.DataFrame(records)


def run_exploratory_analysis(df: pd.DataFrame) -> Path:
    """Generate EDA plots and save them under results/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if df.empty:
        logger.warning("No data for EDA plots.")
        return FIGURES_DIR

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].hist(df["width"], bins=30, color="steelblue", edgecolor="black")
    axes[0, 0].set_title("Image Width Distribution")
    axes[0, 0].set_xlabel("Width (px)")

    axes[0, 1].hist(df["height"], bins=30, color="seagreen", edgecolor="black")
    axes[0, 1].set_title("Image Height Distribution")
    axes[0, 1].set_xlabel("Height (px)")

    axes[1, 0].hist(df["box_width"], bins=30, color="coral", edgecolor="black")
    axes[1, 0].set_title("Plate Bounding Box Width")
    axes[1, 0].set_xlabel("Width (px)")

    axes[1, 1].scatter(df["box_width"], df["box_height"], alpha=0.5, s=12)
    axes[1, 1].set_title("Plate Box Width vs Height")
    axes[1, 1].set_xlabel("Width (px)")
    axes[1, 1].set_ylabel("Height (px)")

    plt.tight_layout()
    output_path = FIGURES_DIR / "eda_summary.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info("Saved EDA figure to %s", output_path)
    return output_path


def write_yolo_label(label_path: Path, boxes: list[BoundingBox], width: int, height: int) -> None:
    """Write YOLO-format label file for one image."""
    lines: list[str] = []
    for box in boxes:
        x_c, y_c, w, h = box.to_yolo(width, height)
        lines.append(
            f"{DETECTION_CLASS_ID} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}"
        )
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _clear_processed_splits() -> None:
    """Remove previous processed YOLO split directories."""
    for directory in (TRAIN_IMAGES_DIR, VAL_IMAGES_DIR, TRAIN_LABELS_DIR, VAL_LABELS_DIR):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)


def convert_to_yolo_format() -> pd.DataFrame:
    """
    Convert PASCAL VOC annotations to YOLO layout with train/val split.

    Returns the annotation summary DataFrame used for EDA.
    """
    if not dataset_is_ready():
        raise RuntimeError(
            "Raw dataset not found. Run the download stage or place files in data/."
        )

    set_random_seed()
    df = build_annotation_dataframe()
    if df.empty:
        raise RuntimeError("No valid image-annotation pairs found.")

    unique_images = sorted(df["image"].unique())
    train_names, val_names = train_test_split(
        unique_images,
        train_size=TRAIN_VAL_SPLIT,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    _clear_processed_splits()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    name_sets = {
        "train": set(train_names),
        "val": set(val_names),
    }
    image_dirs = {"train": TRAIN_IMAGES_DIR, "val": VAL_IMAGES_DIR}
    label_dirs = {"train": TRAIN_LABELS_DIR, "val": VAL_LABELS_DIR}

    for xml_path in sorted(RAW_ANNOTATIONS_DIR.glob("*.xml")):
        stem = xml_path.stem
        image_path = find_image_for_annotation(stem)
        if image_path is None:
            continue
        if image_path.name not in name_sets["train"] and image_path.name not in name_sets["val"]:
            continue

        split = "train" if image_path.name in name_sets["train"] else "val"
        try:
            _, width, height, boxes = parse_voc_annotation(xml_path)
        except (ET.ParseError, ValueError):
            continue

        image = cv2.imread(str(image_path))
        if image is None or not boxes:
            continue

        actual_h, actual_w = image.shape[:2]
        dest_image = image_dirs[split] / image_path.name
        shutil.copy2(image_path, dest_image)
        write_yolo_label(
            label_dirs[split] / f"{image_path.stem}.txt",
            boxes,
            actual_w,
            actual_h,
        )

    logger.info(
        "YOLO dataset prepared: %d train, %d val images",
        len(list(TRAIN_IMAGES_DIR.glob("*"))),
        len(list(VAL_IMAGES_DIR.glob("*"))),
    )
    return df


def create_yolo_data_yaml() -> Path:
    """Create dataset YAML required by Ultralytics YOLO training."""
    yaml_path = YOLO_DATASET_DIR / "data.yaml"
    content = f"""# Auto-generated YOLO dataset config
path: {YOLO_DATASET_DIR.resolve()}
train: images/train
val: images/val
names:
  0: license_plate
"""
    yaml_path.write_text(content, encoding="utf-8")
    logger.info("Wrote %s", yaml_path)
    return yaml_path


def preprocess_dataset(run_eda: bool = True) -> Path:
    """Full preprocessing pipeline: convert annotations and optional EDA."""
    df = convert_to_yolo_format()
    yaml_path = create_yolo_data_yaml()
    if run_eda:
        run_exploratory_analysis(df)
        summary_path = PROCESSED_DIR / "dataset_summary.csv"
        df.to_csv(summary_path, index=False)
        logger.info("Saved dataset summary to %s", summary_path)
    return yaml_path

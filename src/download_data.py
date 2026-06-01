"""Download the car plate detection dataset from Kaggle."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

from src.config import DATA_DIR, KAGGLE_DATASET, RAW_ANNOTATIONS_DIR, RAW_IMAGES_DIR
from src.utils import setup_logging

logger = setup_logging("download")


def _run_kaggle_download(target_dir: Path) -> None:
    """Invoke the Kaggle CLI to download and unzip the dataset."""
    target_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(target_dir),
        "--unzip",
    ]
    logger.info("Running: %s", " ".join(command))
    subprocess.run(command, check=True)


def _organize_extracted_files(data_dir: Path) -> None:
    """
    Move images and annotations into data/images and data/annotations.

    Kaggle archives may nest folders; this normalizes the layout.
    """
    RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    RAW_ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    image_ext = {".jpg", ".jpeg", ".png", ".bmp"}
    for path in data_dir.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".xml":
            destination = RAW_ANNOTATIONS_DIR / path.name
            if path.resolve() != destination.resolve():
                shutil.copy2(path, destination)
        elif suffix in image_ext:
            destination = RAW_IMAGES_DIR / path.name
            if path.resolve() != destination.resolve():
                shutil.copy2(path, destination)

    # Remove stray zip files after extraction
    for zip_path in data_dir.glob("*.zip"):
        zip_path.unlink(missing_ok=True)


def dataset_is_ready(min_images: int = 10) -> bool:
    """Return True when raw images and annotations are present."""
    images = list(RAW_IMAGES_DIR.glob("*.jpg")) + list(RAW_IMAGES_DIR.glob("*.jpeg"))
    annotations = list(RAW_ANNOTATIONS_DIR.glob("*.xml"))
    return len(images) >= min_images and len(annotations) >= min_images


def download_dataset(force: bool = False) -> None:
    """
    Download dataset from Kaggle into data/.

    Requires Kaggle API credentials at ~/.kaggle/kaggle.json.
    """
    if dataset_is_ready() and not force:
        logger.info("Dataset already present in %s", DATA_DIR)
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        _run_kaggle_download(DATA_DIR)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        logger.error(
            "Kaggle download failed: %s. Place images in %s and XML files in %s manually.",
            exc,
            RAW_IMAGES_DIR,
            RAW_ANNOTATIONS_DIR,
        )
        raise

    _organize_extracted_files(DATA_DIR)

    if not dataset_is_ready():
        raise RuntimeError(
            f"Download finished but dataset is incomplete. "
            f"Check {RAW_IMAGES_DIR} and {RAW_ANNOTATIONS_DIR}."
        )

    logger.info("Dataset ready: %d images", len(list(RAW_IMAGES_DIR.glob('*'))))


def extract_local_zip(zip_path: Path) -> None:
    """Extract a manually downloaded Kaggle zip into data/."""
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(DATA_DIR)
    _organize_extracted_files(DATA_DIR)

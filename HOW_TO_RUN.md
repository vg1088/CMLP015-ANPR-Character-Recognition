# How to Run the ANPR Character Recognition Project

This guide explains how to set up the environment, download data, train the model, and run evaluation.

## Prerequisites

- Python 3.10 or newer
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system
- (Optional) NVIDIA GPU with CUDA for faster YOLO training
- Kaggle account and API token for automated dataset download

### System packages (Linux)

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr libgl1
```

### Kaggle API setup

1. Create an API token at https://www.kaggle.com/settings → **Create New Token**.
2. Place `kaggle.json` in `~/.kaggle/` and restrict permissions:

```bash
mkdir -p ~/.kaggle
chmod 600 ~/.kaggle/kaggle.json
```

## 1. Clone and install dependencies

```bash
git clone <repository-url>
cd anpr-character-recognition
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Download the dataset

**Option A – Kaggle CLI (automated)**

```bash
python main.py download
```

**Option B – Manual**

1. Download from https://www.kaggle.com/datasets/andrewmvd/car-plate-detection  
2. Extract images into `data/images/`  
3. Extract XML annotations into `data/annotations/`

## 3. Run the pipeline

### Full pipeline (download → preprocess → train → evaluate)

```bash
python main.py all
```

### Step by step

| Stage | Command | Description |
|-------|---------|-------------|
| Download | `python main.py download` | Fetch dataset from Kaggle into `data/` |
| Preprocess | `python main.py preprocess` | Convert VOC to YOLO, split train/val, EDA plots |
| Train | `python main.py train` | Train YOLOv8 plate detector |
| Evaluate | `python main.py evaluate` | Metrics and sample predictions |
| Predict | `python main.py predict --image path/to/image.jpg` | Single-image inference |

### Training options

```bash
python main.py train --epochs 30 --batch 4 --imgsz 640
```

### Evaluation options

```bash
python main.py evaluate --max-eval-images 100
```

## 4. Outputs

| Location | Contents |
|----------|----------|
| `data/processed/yolo/` | YOLO-format train/val splits and `data.yaml` |
| `models/detection/` | Trained weights (`best.pt`, `last.pt`) |
| `results/figures/` | EDA and metric charts |
| `results/evaluation/` | `evaluation_metrics.json`, CSV reports |
| `results/predictions/` | Annotated prediction images |
| `results/logs/` | Run logs |

## 5. Example: predict on one image

```bash
python main.py predict --image data/images/Cars0.jpg
```

Check `results/predictions/` for the visualization.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `kaggle: command not found` | Run `pip install kaggle` and verify `~/.kaggle/kaggle.json` |
| Tesseract not found | Install system package `tesseract-ocr` |
| CUDA out of memory | Lower batch size: `python main.py train --batch 4` |
| Empty `data/images/` | Run download stage or copy dataset manually |
| Slow training on CPU | Reduce epochs: `python main.py train --epochs 10` |

## Project modules

- `src/download_data.py` – Kaggle download and folder layout
- `src/preprocessing.py` – VOC parsing, YOLO conversion, EDA
- `src/detection_model.py` – YOLO plate detection
- `src/ocr_model.py` – Tesseract character recognition
- `src/training.py` – Training orchestration
- `src/evaluation.py` – Metrics and visualizations
- `main.py` – CLI entry point

For milestone details and objectives, see `README.md` and `docs/PROJECT_WORKFLOW.md`.

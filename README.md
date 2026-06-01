# CMLP015 – ANPR Character Recognition

## Repository Name
`anpr-character-recognition`

## Dataset
Kaggle Dataset: https://www.kaggle.com/datasets/andrewmvd/car-plate-detection

## Project Objective

Develop an Automatic Number Plate Recognition (ANPR) system to detect vehicle license plates and recognize alphanumeric characters using Computer Vision, OCR, and Deep Learning techniques for intelligent transportation and vehicle identification applications.

---

## Milestone 1: Project Setup and Dataset Preparation

### Tasks
- Create GitHub repository structure
- Create a `data/` folder for dataset storage
- Download car plate detection dataset from Kaggle
- Place dataset files inside the `data/` folder
- Organize project folders and files
- Install required Python libraries
- Configure development environment
- Explore dataset structure and annotation files
- Define project workflow and objectives

### Deliverable
Project environment configured and dataset prepared inside the `data/` folder.

---

## Milestone 2: Data Preprocessing and Image Analysis

### Tasks
- Load dataset from the `data/` folder into Python
- Handle missing or corrupted image files
- Parse annotation and bounding box information
- Resize and normalize image inputs
- Perform image preprocessing
- Extract license plate regions from images
- Conduct exploratory data analysis (EDA)
- Apply image augmentation techniques
- Split dataset into training and testing datasets

### Deliverable
Processed dataset ready for ANPR model training.

---

## Milestone 3: Model Development and Training

### Tasks
- Train license plate detection model (YOLO, SSD, or Faster R-CNN)
- Extract detected plate regions
- Implement OCR model using Tesseract or CRNN
- Configure model parameters
- Train character recognition model
- Monitor training accuracy and performance
- Perform hyperparameter tuning
- Save trained model checkpoints
- Improve character recognition accuracy

### Deliverable
Trained ANPR character recognition model.

---

## Milestone 4: Model Evaluation and Results Analysis

### Tasks
- Evaluate detection and OCR performance
- Calculate Precision, Recall, F1-Score, and Character Recognition Accuracy
- Analyze OCR prediction outputs
- Visualize detected license plates and recognized characters
- Identify model limitations
- Document findings and observations
- Update README documentation
- Test ANPR performance on unseen vehicle images

### Deliverable
Final ANPR character recognition system with performance evaluation.

---

## Expected Outcome

Develop an AI-powered Automatic Number Plate Recognition system capable of detecting license plates and accurately extracting vehicle registration numbers from images.

---

## Technologies Used

- Python
- OpenCV
- TensorFlow / PyTorch
- YOLO / Faster R-CNN
- Tesseract OCR
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook

---

## Project Structure

```text
anpr-character-recognition/
│
├── data/
│   ├── images/
│   └── annotations/
│
├── notebooks/
├── models/
├── results/
├── src/
├── requirements.txt
├── README.md
└── main.py
```

---

## Future Improvements

- Improve OCR recognition accuracy
- Support real-time video stream processing
- Add multi-country license plate support
- Optimize detection and recognition speed
- Deploy as a smart parking and traffic monitoring solution

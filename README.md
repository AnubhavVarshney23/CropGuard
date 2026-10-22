# CropGuard — AI-Powered Crop Disease Detection and Advisory System

> **College Minor Project** · Python · PyTorch · MobileNetV3 · PlantVillage

## Overview

CropGuard is an AI-powered system that detects tomato leaf diseases from photographs using a fine-tuned **MobileNetV3-Small** model trained on the PlantVillage dataset. Given a leaf image, it returns the predicted disease class, a confidence score, and curated agricultural advisory guidance.

### Model Performance (Test Set)

| Metric | Score |
|---|---|
| Accuracy | **98.71 %** |
| Macro Precision | 98.46 % |
| Macro Recall | 98.69 % |
| Macro F1 | 98.57 % |
| Weighted F1 | 98.72 % |

## Supported Classes (10 Tomato Conditions)

| Class | Label |
|---|---|
| Bacterial Spot | `Tomato___Bacterial_spot` |
| Early Blight | `Tomato___Early_blight` |
| Late Blight | `Tomato___Late_blight` |
| Leaf Mold | `Tomato___Leaf_Mold` |
| Septoria Leaf Spot | `Tomato___Septoria_leaf_spot` |
| Spider Mites | `Tomato___Spider_mites Two-spotted_spider_mite` |
| Target Spot | `Tomato___Target_Spot` |
| Yellow Leaf Curl Virus | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` |
| Mosaic Virus | `Tomato___Tomato_mosaic_virus` |
| Healthy | `Tomato___healthy` |

## Project Structure

```
CropGuard/
├── src/
│   ├── model_predictor.py   # Inference pipeline (load model → predict → top-k)
│   └── advisory.py          # Advisory knowledge base lookup
├── tests/
│   └── test_backend.py      # Backend unit tests (pytest)
├── data/
│   ├── advisory_kb.json             # Advisory guidance per disease class
│   ├── manifests_color_only/        # Train/val/test CSV manifests (colour images only)
│   └── reports/                     # Dataset inspection reports
├── results/
│   └── mobilenetv3/
│       ├── best_model.pth           # Trained checkpoint (~6 MB, required for inference)
│       ├── training_history.csv     # Per-epoch loss/accuracy log
│       ├── test_confusion_matrix.png
│       ├── test_classification_report.csv
│       ├── test_summary.json        # Final test metrics
│       └── artifacts/
│           └── model_metadata.json  # Architecture, class list, test metrics
├── models/
│   └── best_mobilenetv3_small.pth   # Alternative checkpoint copy
├── reports/
│   └── corrupt_images.csv           # Dataset inspection: corrupt image list
├── cropgaurd.ipynb                  # Training and exploration notebook
├── requirements.txt
└── README.md
```

> **Note:** The raw PlantVillage dataset (`data/raw/`, `PlantVillage-Dataset-master/`) and
> the large full-dataset CSV manifests (`data/manifests/`) are excluded from this repository
> because they are 2.4 GB. Download PlantVillage from Kaggle or the official source.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> GPU (CUDA 13.2) builds of PyTorch are pinned. For CPU-only, replace with the
> appropriate CPU index from [pytorch.org](https://pytorch.org/get-started/locally/).

### 2. Run inference

```python
from src.model_predictor import predict_leaf
from src.advisory import get_advisory

result = predict_leaf("path/to/leaf_image.jpg")
advisory = get_advisory(result)

print(result)
print(advisory)
```

### 3. Run tests

```bash
pytest tests/ -v
```

## Technologies

- **Python 3.13**
- **PyTorch 2.14 + CUDA 13.2** — model training and inference
- **TorchVision 0.29** — MobileNetV3-Small architecture and image transforms
- **Pillow** — image loading and validation
- **pandas / NumPy** — dataset manifests and evaluation metrics
- **pytest** — backend unit tests

## Team

Anubhav Varshney
Anunay Misra
Subham Chaudhary
Khushanshu Parihar
## Disclaimer

CropGuard provides AI-generated image classification and curated general guidance only.
It is **not** a substitute for professional agricultural diagnosis. Consult a local
agricultural expert before making treatment decisions.

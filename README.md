# Human & Animal Detection

A two-stage computer vision pipeline that finds humans and animals in images/video: a pre-trained object detector localizes candidate regions, and a custom-trained CNN classifies each region as Human or Animal.

## ⚠️ Repository Status

**The code in this repo will not run as-is.** `inference.py` and `train.py` both import from a `models` package (`models/detector.py`, `models/classifier.py`) and a `data.dataset` module that are referenced throughout but were **never committed to this repository** — there is no `models/` or `data/` directory in git history. `main.py` is also present but empty (0 bytes; unused). Before running anything below, you need to add:
- `models/detector.py` — wraps `get_detector(pretrained, backbone)`
- `models/classifier.py` — defines `HumanAnimalClassifier`
- `data/dataset.py` — defines `HumanAnimalDataset` and `get_transforms`

The architecture and behavior of each is fully specified in this README (and in `ARCHITECTURE_AND_ANALYSIS.md` / `DOCUMENTATION.md`), so they can be reconstructed from spec.

## Why Two Models Instead of One (e.g. YOLO)

The task intentionally separates **localization** from **classification** rather than using a single end-to-end detector:

1. **Detector — Faster R-CNN** (MobileNetV3 or ResNet-50-FPN backbone, COCO-pretrained): finds *where* objects are. Two-stage detectors trade some speed for higher localization accuracy compared to one-stage detectors like YOLO/SSD.
2. **Classifier — a custom CNN** (`HumanAnimalClassifier`): decides *what* each detected region is (Human vs Animal). Keeping this separate means the classifier can be retrained on a narrower question (e.g. "wolf vs dog") without touching the detector at all.

## End-to-End Flow

```
 Image / video frame
        │
        ▼
 Faster R-CNN detector (COCO-pretrained, frozen)
   - proposes regions of interest across the whole frame
   - "generous filter": keep boxes predicted as person (class 1)
     or any COCO animal class (16-25: bird, cat, dog, horse, ...)
   - drop boxes below the confidence threshold (default 0.5)
   - Non-Max Suppression to collapse overlapping duplicate boxes
        │
        ▼
 Crop each surviving box, resize to 128x128
        │
        ▼
 HumanAnimalClassifier (custom CNN, separately trained)
   - 3x [Conv -> BatchNorm -> ReLU -> MaxPool]  (32 -> 64 -> 128 channels)
   - Flatten -> FC(512) -> Dropout(0.5) -> FC(2)
   - Softmax over {Human, Animal}
        │
        ▼
 Draw annotated boxes on the frame
   - Blue box + "Human" label
   - Red box + "Animal" label
        │
        ▼
 Write annotated frame to outputs/ (video: .avi, image: same format in)
```

**Note:** per `CODE_ANALYSIS_REPORT.md`, the shipped `inference.py` currently bypasses the custom classifier and uses the detector's own COCO class label directly (person vs. animal-class-id) instead, because the classifier was undertrained on a tiny sample dataset and was misclassifying. The classifier path above is the intended design once trained on real data (see Training below) — until then, expect inference to rely on the detector's built-in labels.

## Datasets (no COCO/ImageNet reuse for the classifier)

Trained on domain-specific datasets rather than reusing COCO/ImageNet, to avoid the classifier absorbing irrelevant categories (cars, furniture, etc.) and to force it to generalize:

| Class | Dataset | Why |
|---|---|---|
| Human | [INRIA Person Dataset](http://pascal.inrialpes.fr/data/human/) | Long-standing benchmark for person detection; avoids "selfie-style" shortcuts |
| Animal | [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) | 37 pet categories with high variance in fur/ear/size — forces generalized animal features rather than "dog-only" features |

Expected layout once downloaded (see `DATASET_INSTRUCTIONS.md` for the full download/placement steps):
```
data/
├── train/
│   ├── Human/
│   └── Animal/
└── val/
    ├── Human/
    └── Animal/
```

## Tech Stack

| Layer | Technology |
|---|---|
| Detector | Faster R-CNN (`torchvision`), MobileNetV3 or ResNet-50-FPN backbone, COCO-pretrained |
| Classifier | Custom CNN (`PyTorch`) |
| Video/image I/O | OpenCV |
| Experiment tracking | Weights & Biases (optional) |

## Setup

```bash
pip install -r requirements.txt
```

## Training the Classifier

```bash
python train.py --data_dir data --epochs 20
```
- Trains `HumanAnimalClassifier` on `data/train/` and `data/val/`, logging loss/accuracy to Weights & Biases unless `--no_wandb` is passed.
- Saves a checkpoint to `models/classifier_checkpoint.pth` (configurable via `--save_path`).
- Augmentation: random horizontal flip + color jitter on the training split only.

## Running Inference

```bash
python inference.py
```
- Scans `test_videos/` for images/videos, runs detection + classification on each, and writes annotated output to `outputs/`.
- Video output is written as `.avi`.

## Project Layout

```
inference.py                    Detection + classification pipeline, image/video I/O
train.py                        Classifier training loop (Adam, CrossEntropyLoss, optional W&B)
requirements.txt                Dependencies
ARCHITECTURE_AND_ANALYSIS.md    Design rationale: why two models, why these datasets
DATASET_INSTRUCTIONS.md         Where to download INRIA / Oxford-IIIT Pet and how to place them
CODE_ANALYSIS_REPORT.md         Notes on a classifier-undertraining issue and the workaround applied
DOCUMENTATION.md                File-by-file / function-by-function reference
models/, data/                  NOT PRESENT — see "Repository Status" above
```

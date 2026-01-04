# Human & Animal Detection System
## Complete Code Documentation

---

# 1. PROJECT OVERVIEW

This system detects humans and animals in images/videos using:
- **Model 1**: Faster R-CNN (object detection - finds bounding boxes)
- **Model 2**: Custom CNN (classification - human vs animal)

---

# 2. FILE STRUCTURE

```
Human_and_animal_detection/
├── inference.py          # Main execution file
├── train.py              # Training script
├── requirements.txt      # Dependencies
├── models/
│   ├── __init__.py       # Package init
│   ├── detector.py       # Faster R-CNN
│   └── classifier.py     # Custom CNN
├── data/
│   └── dataset.py        # Dataset loader
├── test_videos/          # Input folder
└── outputs/              # Output folder
```

---

# 3. INFERENCE.PY (MAIN FILE)

## Imports
```python
import torch                    # PyTorch deep learning
import cv2                      # OpenCV for image/video
import argparse                 # Command line arguments
import os                       # File operations
from PIL import Image           # Image processing
from torchvision import transforms  # Image transforms
from torchvision.ops import nms     # Non-max suppression
from tqdm import tqdm           # Progress bar
```

## detect_objects() Function
```python
def detect_objects(img_tensor, detector, conf_thresh=0.5):
```
**Purpose**: Run detector on image and return filtered boxes

**Parameters**:
- `img_tensor`: Image converted to PyTorch tensor
- `detector`: Faster R-CNN model
- `conf_thresh`: Minimum confidence (50%)

**Logic**:
1. Run detector to get all predictions
2. Filter by confidence threshold
3. Keep only person (class 1) and animals (class 16-25)
4. Apply NMS to remove overlapping boxes
5. Return boxes, labels, scores

## draw_box() Function
```python
def draw_box(frame, x1, y1, x2, y2, label, conf, is_human):
```
**Purpose**: Draw bounding box and label on image

**Colors**:
- Blue (255,0,0): Human
- Red (0,0,255): Animal

## process_video() Function
```python
def process_video(video_path, out_path, detector, device):
```
**Purpose**: Process video frame-by-frame

**Steps**:
1. Open video with OpenCV
2. Create output video writer
3. Loop through frames
4. Detect objects in each frame
5. Draw boxes
6. Write to output

## process_image() Function
```python
def process_image(img_path, out_path, detector, device):
```
**Purpose**: Process single image

**Steps**:
1. Read image
2. Detect objects
3. Draw boxes
4. Save output

## main() Function
```python
def main():
```
**Purpose**: Entry point

**Steps**:
1. Parse command line arguments
2. Load detector (Faster R-CNN)
3. Load classifier (Custom CNN)
4. Scan test_videos folder
5. Process each file (image or video)
6. Save results to outputs folder

---

# 4. MODELS/CLASSIFIER.PY

## HumanAnimalClassifier Class
```python
class HumanAnimalClassifier(nn.Module):
```

**Architecture** (128x128 input → 2 classes output):

| Layer | Input | Output | Description |
|-------|-------|--------|-------------|
| conv1 | 3 channels | 32 channels | 3x3 kernel |
| bn1 | 32 | 32 | Batch normalization |
| pool | 64x64 | 32x32 | Max pooling 2x2 |
| conv2 | 32 | 64 | 3x3 kernel |
| bn2 | 64 | 64 | Batch normalization |
| pool | 32x32 | 16x16 | Max pooling 2x2 |
| conv3 | 64 | 128 | 3x3 kernel |
| bn3 | 128 | 128 | Batch normalization |
| fc1 | 128*16*16 | 512 | Fully connected |
| dropout | - | - | 50% dropout |
| fc2 | 512 | 2 | Output (Human/Animal) |

---

# 5. MODELS/DETECTOR.PY

## get_detector() Function
```python
def get_detector(pretrained=True, backbone='mobilenet'):
```

**Purpose**: Load pre-trained Faster R-CNN

**Options**:
- `backbone='mobilenet'`: Faster, good for CPU
- `backbone='resnet'`: More accurate, slower

---

# 6. TRAIN.PY

## Training Process

```python
python train.py --data_dir data --epochs 20
```

**Steps**:
1. Load dataset from data/train/ and data/val/
2. Create DataLoader for batching
3. Initialize model, optimizer (Adam), loss (CrossEntropy)
4. For each epoch:
   - Forward pass
   - Calculate loss
   - Backward pass
   - Update weights
5. Log metrics to wandb
6. Save checkpoint

---

# 7. DATA/DATASET.PY

## HumanAnimalDataset Class
```python
class HumanAnimalDataset(Dataset):
```

**Expected folder structure**:
```
data/
├── train/
│   ├── Human/    (human images)
│   └── Animal/   (animal images)
└── val/
    ├── Human/
    └── Animal/
```

**get_transforms()**: Applies:
- Resize to 128x128
- Random horizontal flip (training only)
- Color jitter (training only)
- Normalize with ImageNet stats

---

# 8. HOW TO RUN

## Detection
```bash
python inference.py
```
- Input: `test_videos/` folder
- Output: `outputs/` folder

## Training
```bash
python train.py --data_dir data --epochs 20
```

---

# 9. KEY CONCEPTS FOR INTERVIEW

## Why Two Models?
- **Detection** (Faster R-CNN): Finds WHERE objects are
- **Classification** (Custom CNN): Decides WHAT they are

## Why Not YOLO?
- Requirement specified "don't use YOLO"
- Faster R-CNN is two-stage (more accurate)

## Why Custom CNN?
- Requirement asked for custom neural network
- 3 conv layers is standard for simple classification

## What is NMS?
- Non-Maximum Suppression
- Removes overlapping duplicate boxes
- Keeps only highest confidence detection

## What is Confidence Threshold?
- Minimum score to show detection (50%)
- Lower = more detections but more false positives
- Higher = fewer detections but more accurate

---

# 10. DEPENDENCIES

```
torch
torchvision
opencv-python
numpy
tqdm
Pillow
wandb (optional, for logging)
```

Install: `pip install -r requirements.txt`

---

*To convert to PDF: Open this file in browser or Word and print as PDF*

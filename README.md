# Human & Animal Detection

Detects humans and animals in images/videos using Faster R-CNN + Custom CNN.

## Setup
```bash
pip install -r requirements.txt
```

## Usage
1. Put images/videos in `test_videos/`
2. Run: `python inference.py`
3. Check results in `outputs/`

## Training
```bash
python train.py --data_dir data --epochs 20
```

## Models
- **Detector**: Faster R-CNN (MobileNet backbone)
- **Classifier**: Custom CNN (3 conv layers)

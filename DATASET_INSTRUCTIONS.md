
# Dataset Download and Setup Instructions

Since we are strictly avoiding COCO/ImageNet, you need to manually download the following datasets and place them in the `data/` folder.

## 1. Directory Structure
Ensure your folder looks EXACTLY like this:

```
Human_and_animal_detection/
├── data/
│   ├── train/
│   │   ├── Human/    <-- Put INRIA training positive images here
│   │   └── Animal/   <-- Put Oxford-IIIT Pet images here
│   └── val/
│       ├── Human/    <-- Put INRIA test positive images here
│       └── Animal/   <-- Put a subset of Pet images here
```

## 2. Download Links

### A. Humans - INRIA Person Dataset
*   **Source**: [http://pascal.inrialpes.fr/data/human/](http://pascal.inrialpes.fr/data/human/)
*   **Action**: 
    1.  Download the dataset (tar/zip).
    2.  Extract the `Train/pos` images into `data/train/Human/`.
    3.  Extract the `Test/pos` images into `data/val/Human/`.

### B. Animals - Oxford-IIIT Pet Dataset
*   **Source**: [https://www.robots.ox.ac.uk/~vgg/data/pets/](https://www.robots.ox.ac.uk/~vgg/data/pets/)
*   **Action**:
    1.  Download `images.tar.gz`.
    2.  Extract the images.
    3.  Move ~80% of them into `data/train/Animal/`.
    4.  Move ~20% of them into `data/val/Animal/`.

## 3. Quick Run (Sanity Check)
If you just want to verify the code works before downloading GBs of data, the `python data/setup_sample.py` script has already downloaded 4 sample images for you. You can run:

```bash
python train.py --epochs 1 --no_wandb
```

This will run a quick training loop on the sample images.

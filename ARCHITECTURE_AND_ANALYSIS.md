
# Deep Analysis & Architecture Decisions

## 1. Problem Statement Analysis
The task is to build a robust system capable of **detecting** and **classifying** objects as either **Human** or **Animal** in video streams. 
Crucially, the user requires a **two-model approach**:
1.  **Object Detection Model**: For localization.
2.  **Classification Model**: For assigning the specific class (Human/Animal).

This design differs from standard end-to-end Object Detection (like YOLO or SSD) which does both in one pass. The explicit separation allows for modularity and specific optimization of the classification task using a custom architecture, fulfilling the "Option 1" requirement.

## 2. Dataset Strategy
### Constraints & Choices
*   **Constraint**: No COCO or ImageNet.
*   **Selected Strategy**: Domain-specific datasets are superior for specialized tasks as they reduce class imbalance from irrelevant categories (like cars, furniture).

### Dataset 1: Humans -> **INRIA Person Dataset**
*   **Description**: Contains images of people in diverse environments (city, nature) standing, walking, etc.
*   **Why**: It is the gold standard for person detection benchmarks before deep learning took over, offering high-quality, focused ground truth. It prevents the model from learning shortcuts found in "selfie" style datasets.

### Dataset 2: Animals -> **Oxford-IIIT Pet Dataset**
*   **Description**: 37 categories of pets with roughly 200 images for each class.
*   **Why**: It provides a high variance of "Animal" features (fur textures, ear shapes, varying sizes). This forces the classifier to learn generalized animal features rather than just "dog" features.

## 3. Architecture Design (The "Why")

### Stage 1: The Detector (Localization)
**Choice**: `Faster R-CNN with ResNet-50-FPN`
*   **Why Option 2 (Pre-trained)?**: Building a robust object LOCALIZER from scratch requires massive datasets and compute. Using a pre-trained RPN (Region Proposal Network) is standard industry practice.
*   **Mechanism**:
    1.  **Backbone (ResNet-50)**: Extracts deep features.
    2.  **FPN (Feature Pyramid Network)**: Handles objects at different scales (small animals vs large humans).
    3.  **RPN**: Proposes "Regions of Interest" (RoIs) where an object *might* be.
    4.  **Role in Pipeline**: We use this strictly to *find* the boxes. We filter these boxes to ensure we only pass "animate-looking" regions to our custom classifier.

### Stage 2: The Classifier (Differentiation)
**Choice**: `Custom CNN (HumanAnimalNet)`
*   **Why Option 1 (Custom)?**: To demonstrate deep learning fundamentals.
*   **Architecture Details**:
    *   **Input**: 128x128 RGB crops (resized from Detector output).
    *   **Conv Block 1**: `Conv2d(3->32)` + `BatchNorm` + `ReLU` + `MaxPool`. Captures low-level edges/colors.
    *   **Conv Block 2**: `Conv2d(32->64)`... Captures textures (fur vs skin).
    *   **Conv Block 3**: `Conv2d(64->128)`... Captures high-level parts (faces, limbs).
    *   **Fully Connected**: Flatten -> 512 neurons -> Dropout (0.5) -> 2 Output Classes.
    *   **Dropout**: Crucial for preventing overfitting on small custom datasets.

## 4. Training Methodology
*   **Loss Function**: `CrossEntropyLoss` (Standard for multi-class classification).
*   **Optimizer**: `Adam` (Adaptive learning rates generally converge faster than SGD for this scale).
*   **Augmentation**: 
    *   `RandomHorizontalFlip`: Humans/Animals look the same mirrored.
    *   `ColorJitter`: Robustness against lighting updates in videos.
*   **Metrics**: Accuracy (Simple interpretable metric) + Loss tracked via `wandb` for visualization.

## 5. Inference Pipeline Logic
1.  **Frame Extraction**: Read video frame-by-frame.
2.  **Detection Pass**: 
    *   Faster R-CNN scans the whole image.
    *   We employ a "Generous Filter": We take boxes that the detector thinks are 'Person', 'Dog', 'Cat', 'Bird', etc.
3.  **Crop & Process**:
    *   Extract ROI.
    *   Resize to 128x128 (Input for Custom Net).
4.  **Classification Pass**:
    *   Custom CNN predicts `Softmax(Animal, Human)`.
    *   If Confidence > Threshold -> Draw Box.
5.  **Visualization**:
    *   **Blue Box**: Human.
    *   **Red Box**: Animal.
    *   Write annotated frame to video.

## 6. Business/Life Impact
This system is designed not just as a toy project but as a **modular foundation**.
*   **Scalability**: You can swap the detector for a faster one (like MobileNet-SSD) for edge devices without retraining the classifier.
*   **Specialization**: You can retrain *only* the classifier if you need to detect "Soldier vs Civilian" or "Wolf vs Dog" without touching the complex detector.

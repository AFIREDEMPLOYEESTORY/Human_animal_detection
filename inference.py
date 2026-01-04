import torch
import cv2
import argparse
import os
from PIL import Image
from torchvision import transforms
from torchvision.ops import nms
from tqdm import tqdm

from models import get_detector, HumanAnimalClassifier


def detect_objects(img_tensor, detector, conf_thresh=0.5):
    with torch.no_grad():
        preds = detector([img_tensor])[0]
    
    boxes = preds['boxes']
    scores = preds['scores']
    labels = preds['labels']
    
    result_boxes = []
    result_labels = []
    result_scores = []
    
    animal_classes = list(range(16, 26))
    
    for i in range(len(scores)):
        if scores[i] > conf_thresh:
            cls = labels[i].item()
            if cls == 1 or cls in animal_classes:
                result_boxes.append(boxes[i])
                result_labels.append(1 if cls == 1 else 0)
                result_scores.append(scores[i].item())
    
    if len(result_boxes) == 0:
        return [], [], []
    
    boxes_t = torch.stack(result_boxes)
    scores_t = torch.tensor(result_scores)
    keep = nms(boxes_t, scores_t, 0.5)
    
    return [result_boxes[i] for i in keep], [result_labels[i] for i in keep], [result_scores[i] for i in keep]


def draw_box(frame, x1, y1, x2, y2, label, conf, is_human):
    color = (255, 0, 0) if is_human else (0, 0, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    
    text = f"{label} {int(conf*100)}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.9, 2)
    
    ty = max(y1 - 5, th + 5)
    cv2.rectangle(frame, (x1, ty - th - 5), (x1 + tw + 10, ty + 5), color, -1)
    cv2.putText(frame, text, (x1 + 5, ty), font, 0.9, (255, 255, 255), 2)


def process_video(video_path, out_path, detector, device):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open: {video_path}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = out_path.rsplit('.', 1)[0] + '.avi'
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'XVID'), fps, (w, h))

    print(f"Processing {video_path} ({total} frames)...")
    pbar = tqdm(total=total, unit="frame")
    
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        count += 1
        pbar.update(1)
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = transforms.functional.to_tensor(Image.fromarray(rgb)).to(device)
        
        boxes, lbls, scores = detect_objects(tensor, detector)
        
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box.int().tolist()
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue
            
            lbl = "Human" if lbls[i] == 1 else "Animal"
            draw_box(frame, x1, y1, x2, y2, lbl, scores[i], lbls[i] == 1)
        
        if count % 30 == 0:
            tqdm.write(f"Frame {count}: {len(boxes)} detections")
        
        writer.write(frame)
    
    cap.release()
    writer.release()
    pbar.close()
    print(f"Saved: {out_path}")


def process_image(img_path, out_path, detector, device):
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"Cannot read: {img_path}")
        return
    
    h, w = frame.shape[:2]
    
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = transforms.functional.to_tensor(Image.fromarray(rgb)).to(device)
    
    boxes, lbls, scores = detect_objects(tensor, detector)
    
    print(f"Processing {img_path}... {len(boxes)} objects found")
    
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.int().tolist()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 - x1 < 10 or y2 - y1 < 10:
            continue
        
        lbl = "Human" if lbls[i] == 1 else "Animal"
        draw_box(frame, x1, y1, x2, y2, lbl, scores[i], lbls[i] == 1)
    
    cv2.imwrite(out_path, frame)
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="test_videos")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--fast", action="store_true", default=True)
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    backbone = 'mobilenet' if args.fast else 'resnet'
    detector = get_detector(pretrained=True, backbone=backbone).to(device)
    detector.eval()
    print("Detector loaded")
    
    classifier = HumanAnimalClassifier().to(device)
    ckpt = "models/classifier_checkpoint.pth"
    if os.path.exists(ckpt):
        classifier.load_state_dict(torch.load(ckpt, map_location=device))
    classifier.eval()
    print("Classifier loaded")
    
    os.makedirs(args.output, exist_ok=True)
    
    vid_ext = ('.mp4', '.avi', '.mov', '.mkv')
    img_ext = ('.jpg', '.jpeg', '.png', '.bmp')
    
    for f in os.listdir(args.input):
        fpath = os.path.join(args.input, f)
        opath = os.path.join(args.output, f)
        
        if f.lower().endswith(vid_ext):
            process_video(fpath, opath, detector, device)
        elif f.lower().endswith(img_ext):
            process_image(fpath, opath, detector, device)
    
    print("\nDone! Check outputs folder.")


if __name__ == "__main__":
    main()

import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import os
from tqdm import tqdm

from models import HumanAnimalClassifier
from data.dataset import HumanAnimalDataset, get_transforms

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def train_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for images, labels in tqdm(loader, desc=f"Epoch {epoch}"):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, pred = outputs.max(1)
        total += labels.size(0)
        correct += pred.eq(labels).sum().item()
    
    return total_loss / len(loader), 100 * correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
    
    return total_loss / len(loader), 100 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--save_path", default="models/classifier_checkpoint.pth")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using: {device}")
    
    if not args.no_wandb and WANDB_AVAILABLE:
        wandb.init(project="human-animal-detection", config=vars(args))
    
    train_data = HumanAnimalDataset(os.path.join(args.data_dir, 'train'), get_transforms(True))
    val_data = HumanAnimalDataset(os.path.join(args.data_dir, 'val'), get_transforms(False))
    
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    model = HumanAnimalClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        if len(val_data) > 0:
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            print(f"Epoch {epoch}: Train Loss={train_loss:.4f} Acc={train_acc:.1f}% | Val Loss={val_loss:.4f} Acc={val_acc:.1f}%")
            
            if not args.no_wandb and WANDB_AVAILABLE:
                wandb.log({"train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc})
        else:
            print(f"Epoch {epoch}: Train Loss={train_loss:.4f} Acc={train_acc:.1f}%")
        
        torch.save(model.state_dict(), args.save_path)
    
    print("Training complete.")
    if not args.no_wandb and WANDB_AVAILABLE:
        wandb.finish()


if __name__ == "__main__":
    main()

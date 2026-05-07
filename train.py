import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os
from tqdm import tqdm
import json
import time

# Import your modules (adjust path if running from Colab)
from models.resnet_baseline import ResNet50Baseline
from data.dataset import PneumoniaDataset
from config import *

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch in tqdm(loader, desc="Training"):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).int()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }

def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Paths – change these according to where your dataset is in Colab
    # For Colab: after running kagglehub, path variable contains dataset root
    # For local: adjust to your folder
    # We'll let the user set these through environment or arguments.
    # For now, we assume they are defined in config.py or passed.
    # To keep it flexible, we'll allow the script to take arguments.
    # For simplicity, I'll comment out and you can modify manually.
    
    # Example for Colab after kagglehub:
    # dataset_root = path  (from kagglehub)
    # metadata_csv = os.path.join(dataset_root, 'stage2_train_metadata.csv')
    # image_dir = os.path.join(dataset_root, 'Training')
    
    # For now, raise error if not set:
    if 'dataset_root' not in globals():
        raise ValueError("Please set dataset_root variable to the path from kagglehub")
    
    metadata_csv = os.path.join(dataset_root, 'stage2_train_metadata.csv')
    image_dir = os.path.join(dataset_root, 'Training')
    
    # Create full dataset
    full_dataset = PneumoniaDataset(
        metadata_csv=metadata_csv,
        image_dir=image_dir,
        transform=None,  # we'll use default valid transform (resize only)
        img_size=IMG_SIZE,
        use_clahe=True,
        return_bbox_mask=False
    )
    
    # Split train/val
    val_size = int(0.2 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    model = ResNet50Baseline(pretrained=True, dropout_rate=DROPOUT_RATE).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()
    
    best_val_recall = 0
    best_epoch = 0
    patience_counter = 0
    
    results = {'train_loss': [], 'val_metrics': []}
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, device)
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f}, Recall: {val_metrics['recall']:.4f}, AUC: {val_metrics['auc']:.4f}")
        
        results['train_loss'].append(train_loss)
        results['val_metrics'].append(val_metrics)
        
        # Early stopping based on recall
        if val_metrics['recall'] > best_val_recall:
            best_val_recall = val_metrics['recall']
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
            print("Saved best model")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    print(f"\nBest Validation Recall: {best_val_recall:.4f} at epoch {best_epoch+1}")
    
    # Save results to JSON
    with open('baseline_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Load best model and final evaluation on validation set
    model.load_state_dict(torch.load('best_model.pth'))
    final_metrics = evaluate(model, val_loader, device)
    print("\nFinal Metrics on Validation Set:")
    for k, v in final_metrics.items():
        print(f"{k}: {v:.4f}")
    
    # Save final metrics separately
    with open('final_metrics.json', 'w') as f:
        json.dump(final_metrics, f, indent=2)

if __name__ == "__main__":
    main()
# data/dataset.py
import os
import cv2
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from .preprocessing import apply_clahe, normalize, get_train_augmentation, get_valid_transform
from .utils import bbox_to_mask

class PneumoniaDataset(Dataset):
    def __init__(self, metadata_csv, image_dir, transform=None, img_size=512, use_clahe=True, return_bbox_mask=False):
        self.metadata = pd.read_csv(metadata_csv)
        self.image_dir = image_dir
        self.img_size = img_size
        self.use_clahe = use_clahe
        self.return_bbox_mask = return_bbox_mask
        self.transform = transform if transform else get_valid_transform(img_size)
        
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        img_id = row['patientId']
        label = int(row['Target'])
        img_path = os.path.join(self.image_dir, "Images", f"{img_id}.png")
        
        # Load image (grayscale or RGB – this dataset is grayscale but saved as RGB)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        
        # Convert to 3-channel (CNNs expect 3 channels)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Apply CLAHE
        if self.use_clahe:
            image = apply_clahe(image)
        
        # Apply transforms (resize, augmentations)
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        # Normalize to zero mean unit variance (per image, already Z-scored)
        image = normalize(image)
        
        # Convert to tensor (C, H, W)
        image = np.transpose(image, (2, 0, 1)).astype(np.float32)
        
        if self.return_bbox_mask and label == 1:
            bbox = (int(row['x']), int(row['y']), int(row['width']), int(row['height']))
            # Note: bbox coordinates are original size; we need to scale to img_size if image was resized.
            # Here we assume resizing done by transform; we need to apply same scaling to bbox.
            # For simplicity in Day 1, we'll return mask of same size as image after transform.
            # We'll handle scaling by using the transform's parameters. For now, return None.
            # We'll improve this on Day 4.
            mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        else:
            mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        
        return {
            'image': image,
            'label': torch.tensor(label, dtype=torch.float32),
            'mask': torch.tensor(mask, dtype=torch.float32),
            'patient_id': img_id
        }
        
# Add torch import at top of file
import torch
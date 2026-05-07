# data/preprocessing.py
import cv2
import numpy as np
import albumentations as A

def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, grid_size: tuple = (8, 8)) -> np.ndarray:
    """Apply CLAHE to grayscale or RGB image."""
    if len(image.shape) == 3:
        # Convert to LAB, apply CLAHE on L channel, convert back
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    else:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        return clahe.apply(image)

def normalize(image: np.ndarray) -> np.ndarray:
    """Z-score normalization per image (not global)."""
    mean = np.mean(image)
    std = np.std(image) + 1e-8
    return (image - mean) / std

def get_train_augmentation(img_size: int = 512):
    """Augmentation pipeline for training."""
    return A.Compose([
        A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.8, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.Resize(height=img_size, width=img_size),
    ])

def get_valid_transform(img_size: int = 512):
    """Validation transform (only resize and normalize, no augmentation)."""
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
    ])
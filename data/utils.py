# data/utils.py
import numpy as np
from typing import Tuple, Optional

def bbox_to_mask(bbox: Tuple[int, int, int, int], img_size: Tuple[int, int]) -> np.ndarray:
    """
    Convert bounding box (x, y, w, h) to binary mask of shape (H, W).
    bbox: (x, y, width, height) – coordinates from original RSNA CSV
    img_size: (height, width) of the image (after any resizing)
    """
    x, y, w, h = bbox
    h_img, w_img = img_size
    mask = np.zeros((h_img, w_img), dtype=np.uint8)
    
    # Ensure coordinates are within image
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)
    
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return mask
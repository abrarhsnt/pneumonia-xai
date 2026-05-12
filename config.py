# config.py
import torch

# Data
IMG_SIZE = 512
BATCH_SIZE = 32
NUM_WORKERS = 4

# Training
EPOCHS = 15
LEARNING_RATE = 1e-4
PATIENCE = 10  # early stopping
WEIGHT_DECAY = 1e-5

# Focal Loss
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.25

# Model
DROPOUT_RATE = 0.5

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Random seed
SEED = 42

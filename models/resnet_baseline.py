import torch.nn as nn
import torchvision.models as models

class ResNet50Baseline(nn.Module):
    def __init__(self, pretrained=True, dropout_rate=0.5):
        super().__init__()
        self.backbone = models.resnet50(weights='DEFAULT' if pretrained else None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, 1)
        )
    
    def forward(self, x):
        return self.backbone(x).squeeze(-1)
import torch
import torch.nn as nn
import torchvision.models as models


class CNNTemporalAvg(nn.Module):
    def __init__(self, num_classes: int = 6):
        super().__init__()

        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # remove final classifier
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])  # -> (B, 512, 1, 1)

        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        """
        x: (B, T, C, H, W)
        return: (B, num_classes)
        """
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)                  # (B*T, C, H, W)

        feats = self.feature_extractor(x)           # (B*T, 512, 1, 1)
        feats = feats.view(B, T, 512)               # (B, T, 512)

        feats = feats.mean(dim=1)                   # temporal avg -> (B, 512)
        out = self.classifier(feats)                # (B, num_classes)
        return out

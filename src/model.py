import torch.nn as nn
from config import CONV_BLOCKS, N_CLASSES, POOL


class ECGNet(nn.Module):
    """Small 1D-CNN baseline for single-beat ECG classification."""

    def __init__(self, n_classes=N_CLASSES):
        super().__init__()
        layers = []
        for cin, cout, k in CONV_BLOCKS:
            layers += [
                nn.Conv1d(cin, cout, k, padding=k // 2),
                nn.BatchNorm1d(cout),
                nn.ReLU(),
                nn.MaxPool1d(POOL),
            ]
        self.features = nn.Sequential(*layers)
        last = CONV_BLOCKS[-1][1]
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(last, n_classes)
        )

    def forward(self, x):          # x: (batch, 1, 187)
        return self.head(self.features(x))
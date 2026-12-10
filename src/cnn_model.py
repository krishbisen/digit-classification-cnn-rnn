import torch
import torch.nn as nn

class DigitCNN(nn.Module):
    """VGG-style CNN: 2 conv blocks (2x Conv-BN-ReLU each) + FC head. ~468K params."""
    def __init__(self, dropout_fc=0.5, dropout_head=0.3, hidden=128, num_classes=10):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 32), block(32, 64))   # 28->14->7
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout_fc),
            nn.Linear(64 * 7 * 7, hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout_head), nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))

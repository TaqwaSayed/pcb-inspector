"""Small CNN (supervised) and the same Encoder reused by SimCLR. Input: 3x64x64 (test, template, |diff|)."""
import torch.nn as nn
def _blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.f = nn.Sequential(_blk(3, 32), _blk(32, 64), _blk(64, 128), _blk(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    def forward(self, x): return self.f(x)
class Classifier(nn.Module):
    def __init__(self, n=7):
        super().__init__(); self.enc = Encoder(); self.head = nn.Linear(128, n)
    def forward(self, x): return self.head(self.enc(x))

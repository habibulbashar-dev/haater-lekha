import torch.nn as nn

CHANNELS = (24, 48, 96)


def network(classes=60, hidden=128):
    """Three pairs of 3x3 convolutions, then two dense layers. 32x32 -> 16 -> 8 -> 4."""
    layers, last = [], 1
    for c in CHANNELS:
        for _ in range(2):
            layers += [nn.Conv2d(last, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            last = c
        layers += [nn.MaxPool2d(2)]
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.35), nn.Linear(last * 16, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, classes))

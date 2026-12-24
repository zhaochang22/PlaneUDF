import math

import torch
from torch import nn


def layer(inputs, outputs, device):
    transform = nn.Linear(inputs, outputs, device=device)
    if outputs == 1:
        nn.init.normal_(transform.weight, math.sqrt(math.pi / inputs), 0.0001)
        nn.init.constant_(transform.bias, -0.5)
    else:
        nn.init.normal_(transform.weight, std=math.sqrt(2 / outputs))
        nn.init.zeros_(transform.bias)
    return nn.utils.parametrizations.weight_norm(transform)


def block(widths, device):
    modules = []
    for inputs, outputs in zip(widths, widths[1:]):
        modules.extend([layer(inputs, outputs, device), nn.ReLU()])
    return nn.Sequential(*modules)


class DistanceField(nn.Module):
    """Fixed MB-UDF MLP architecture for all PlaneUDF variants."""

    def __init__(self, device):
        super().__init__()
        self.encoder = block([3, 256, 256, 256, 253], device)
        self.decoder = block([256] * 5, device)
        self.readout = layer(256, 1, device)

    def forward(self, points):
        features = torch.cat((self.encoder(points), points), dim=1)
        return self.readout(self.decoder(features / math.sqrt(2))).abs()

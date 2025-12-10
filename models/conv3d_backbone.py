
import torch.nn as nn


class Conv3DBackbone(nn.Module):
    """Lightweight 3D CNN backbone for feature extraction from T1 MRI."""

    def __init__(self, in_channels=1, base_channels=16):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, 3, padding=1),
            nn.InstanceNorm3d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels, base_channels, 3, padding=1),
            nn.InstanceNorm3d(base_channels),
            nn.ReLU(inplace=True),
        )

        self.block2 = nn.Sequential(
            nn.Conv3d(base_channels, base_channels * 2, 3, stride=2, padding=1),
            nn.InstanceNorm3d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.InstanceNorm3d(base_channels * 2),
            nn.ReLU(inplace=True),
        )

        self.block3 = nn.Sequential(
            nn.Conv3d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1),
            nn.InstanceNorm3d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.InstanceNorm3d(base_channels * 4),
            nn.ReLU(inplace=True),
        )

        self.out_channels = base_channels * 4

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return x

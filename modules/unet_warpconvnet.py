# Copyright 2026 Jiyue He
# Contact: jiyuehe@alumni.upenn.edu
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn
from warpconvnet.geometry.types.voxels import Voxels
from warpconvnet.nn.functional.sparse_conv import spatially_sparse_conv
from warpconvnet.nn.modules.sequential import Sequential
from warpconvnet.nn.modules.sparse_conv import SparseConv3d
from warpconvnet.nn.modules.sparse_pool import SparseMaxPool


class AlignedConv3d(SparseConv3d):
    """Stride-one 3x3 convolution with temporary channel alignment for GPU kernels."""

    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, kernel_size=3, bias=False)
        self.padding = (-in_channels) % 16

    def forward(self, x):
        if not self.padding:
            return super().forward(x)
        # Zero-pad both operands for this call only. The parameter stays [27, 500, 64].
        features = nn.functional.pad(x.feature_tensor, (0, self.padding))
        weight = nn.functional.pad(self.weight, (0, 0, 0, self.padding))
        return spatially_sparse_conv(
            x.replace(batched_features=features), weight, self.kernel_size,
            fwd_algo=self.fwd_algo, dgrad_algo=self.dgrad_algo, wgrad_algo=self.wgrad_algo,
        )


class DoubleConv(nn.Module):
    """Two stride-one sparse convolutions and a residual projection."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = AlignedConv3d(in_channels, out_channels)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = SparseConv3d(out_channels, out_channels, kernel_size=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Identity() if in_channels == out_channels else Sequential(
            SparseConv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
        )

    def forward(self, x):
        out = self.conv1(x)
        out = out.replace(batched_features=self.bn1(out.feature_tensor).relu())
        out = self.conv2(out)
        features = self.bn2(out.feature_tensor) + self.shortcut(x).feature_tensor
        return out.replace(batched_features=features.relu())


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = SparseMaxPool(kernel_size=2, stride=2)
        self.double_conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        return self.double_conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = SparseConv3d(
            in_channels, out_channels, kernel_size=4, stride=2, transposed=True, bias=False
        )
        self.double_conv = DoubleConv(2 * out_channels, out_channels)

    def forward(self, x, skip):
        # Target the encoder coordinates explicitly, including their row order.
        up = self.up(x, skip)
        features = torch.cat((skip.feature_tensor, up.feature_tensor), dim=1)
        return self.double_conv(skip.replace(batched_features=features))


class WarpUNet(nn.Module):
    """Predict one activation time or three flutter features per input voxel."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        if out_channels not in (1, 3):
            raise ValueError('Expected 1 focal channel or 3 flutter channels.')
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.up1 = Up(512, 256)
        self.up2 = Up(256, 128)
        self.up3 = Up(128, 64)
        self.outc = SparseConv3d(64, out_channels, kernel_size=1, bias=False)

    def forward(self, x: Voxels) -> Voxels:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        out = self.outc(x)
        features = out.feature_tensor
        if features.shape[1] == 1:
            features = features.sigmoid()
        else:
            # sin(phase), cos(phase), probability of a non-conductive region
            features = torch.cat((features[:, :2].tanh(), features[:, 2:].sigmoid()), dim=1)
        return out.replace(batched_features=features)

    def load_checkpoint(self, path):
        """Read native or original ArrhythmiaNet weights without changing the source file."""
        weights = torch.load(path, map_location='cpu', weights_only=True)
        if 'inc.conv1.kernel' in weights:
            weights = convert_minkowski_weights(weights)
        self.load_state_dict(weights)


def convert_minkowski_weights(weights):
    """Translate this U-Net's MinkowskiEngine state dict to WarpConvNet."""
    converted = {}
    for name, value in weights.items():
        if name.endswith('.kernel'):
            name = name.replace('outc.conv.', 'outc.').removesuffix('.kernel') + '.weight'
            if value.ndim == 2:
                # The old 1x1 convolution stored only the channel dimensions.
                value = value.unsqueeze(0)
            else:
                # The fastest varying kernel axis changes from x to z.
                # This applies to the decoder's transposed convolutions too.
                k = {27: 3, 64: 4}[value.shape[0]]
                value = value.view(k, k, k, *value.shape[1:]).transpose(0, 2).reshape_as(value)
        else:
            # MinkowskiBatchNorm wrapped an ordinary BatchNorm1d called bn.
            name = name.replace('.bn.', '.')
        converted[name] = value
    return converted

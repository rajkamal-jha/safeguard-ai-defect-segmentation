
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. RESNET BASIC BLOCK
# ============================================================

class BasicBlock(nn.Module):

    expansion = 1

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        dilation=1
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = None

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):

        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)

        return out


# ============================================================
# 2. RESNET34 ENCODER - OUTPUT STRIDE 8
# ============================================================

class ResNet34Encoder(nn.Module):

    def __init__(self, in_channels=3):
        super().__init__()

        self.in_channels = 64

        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=3,
                stride=2,
                padding=1
            )
        )

        # 1/4 resolution
        self.layer1 = self._make_layer(
            out_channels=64,
            blocks=3,
            stride=1,
            dilation=1
        )

        # 1/8 resolution
        self.layer2 = self._make_layer(
            out_channels=128,
            blocks=4,
            stride=2,
            dilation=1
        )

        # Preserve 1/8 resolution using dilation 2
        self.layer3 = self._make_layer(
            out_channels=256,
            blocks=6,
            stride=1,
            dilation=2
        )

        # Preserve 1/8 resolution using dilation 4
        self.layer4 = self._make_layer(
            out_channels=512,
            blocks=3,
            stride=1,
            dilation=4
        )

    def _make_layer(
        self,
        out_channels,
        blocks,
        stride=1,
        dilation=1
    ):

        layers = [
            BasicBlock(
                self.in_channels,
                out_channels,
                stride=stride,
                dilation=dilation
            )
        ]

        self.in_channels = out_channels

        for _ in range(1, blocks):
            layers.append(
                BasicBlock(
                    self.in_channels,
                    out_channels,
                    stride=1,
                    dilation=dilation
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x):

        x = self.stem(x)

        low_level = self.layer1(x)

        x = self.layer2(low_level)
        x = self.layer3(x)
        high_level = self.layer4(x)

        return low_level, high_level


# ============================================================
# 3. ASPP BRANCH
# ============================================================

class ASPPBranch(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        dilation
    ):
        super().__init__()

        if dilation == 1:

            self.conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            )

        else:

            self.conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False
            )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        return x


# ============================================================
# 4. ASPP - ATR0US SPATIAL PYRAMID POOLING
# ============================================================

class ASPP(nn.Module):

    def __init__(
        self,
        in_channels=512,
        out_channels=256,
        rates=(1, 2, 4, 6)
    ):
        super().__init__()

        self.branches = nn.ModuleList([

            ASPPBranch(
                in_channels,
                out_channels,
                dilation=rate
            )

            for rate in rates
        ])

        # Global context branch
        self.global_pool = nn.Sequential(

            nn.AdaptiveAvgPool2d(1),

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),

            nn.ReLU(inplace=True)
        )

        self.project = nn.Sequential(

            nn.Conv2d(
                out_channels * (len(rates) + 1),
                out_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, x):

        features = [
            branch(x)
            for branch in self.branches
        ]

        pooled = self.global_pool(x)

        pooled = F.interpolate(
            pooled,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        features.append(pooled)

        x = torch.cat(features, dim=1)

        return self.project(x)


# ============================================================
# 5. DECODER
# ============================================================

class Decoder(nn.Module):

    def __init__(
        self,
        high_channels=256,
        low_channels=64,
        low_projection_channels=64,
        out_channels=256
    ):
        super().__init__()

        # Project low-level features
        self.low_projection = nn.Sequential(

            nn.Conv2d(
                low_channels,
                low_projection_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(low_projection_channels),
            nn.ReLU(inplace=True)
        )

        # Feature fusion
        self.conv = nn.Sequential(

            nn.Conv2d(
                high_channels + low_projection_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, high_level, low_level):

        high_level = F.interpolate(
            high_level,
            size=low_level.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        low_level = self.low_projection(low_level)

        x = torch.cat(
            [high_level, low_level],
            dim=1
        )

        return self.conv(x)


# ============================================================
# 6. COMPLETE DEEPLABV3+
# ============================================================

class DeepLabV3Plus(nn.Module):

    def __init__(
        self,
        in_channels=3,
        num_classes=4
    ):
        super().__init__()

        self.encoder = ResNet34Encoder(
            in_channels=in_channels
        )

        self.aspp = ASPP(
            in_channels=512,
            out_channels=256,
            rates=(1, 2, 4, 6)
        )

        self.decoder = Decoder(
            high_channels=256,
            low_channels=64,
            low_projection_channels=64,
            out_channels=256
        )

        self.output = nn.Conv2d(
            256,
            num_classes,
            kernel_size=1
        )

        self._initialize_weights()

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.BatchNorm2d):

                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):

        input_size = x.shape[-2:]

        low_level, high_level = self.encoder(x)

        x = self.aspp(high_level)

        x = self.decoder(
            x,
            low_level
        )

        x = self.output(x)

        x = F.interpolate(
            x,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

        return x

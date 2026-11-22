import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """
    Basic two-convolution residual block.

    The shortcut uses identity when channel counts match, otherwise a
    1x1 projection aligns the input with the residual branch.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

        self.activation = nn.GELU()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.activation(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.activation(out)

        return out


class ResidualUNetPlusPlus(nn.Module):
    """
    Residual U-Net++ with nested dense skip connections.

    This is a custom encoder-decoder trained from scratch. It does not use
    a pretrained ResNet encoder.

    Args:
        in_channels: Number of input channels.
        num_classes: Number of segmentation output channels.
        base_channels: Width of the first encoder stage.

    Input:
        (B, in_channels, H, W)

    Output:
        (B, num_classes, H, W)

    Deep supervision is disabled. The final node X(0, 4) produces logits.
    """

    def __init__(
        self,
        in_channels=3,
        num_classes=4,
        base_channels=32,
    ):
        super().__init__()

        if in_channels < 1:
            raise ValueError("in_channels must be positive.")
        if num_classes < 1:
            raise ValueError("num_classes must be positive.")
        if base_channels < 1:
            raise ValueError("base_channels must be positive.")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels

        channels = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        ]

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder column: X(0,0), X(1,0), ..., X(4,0).
        self.encoder = nn.ModuleList([
            ResidualBlock(in_channels, channels[0]),
            ResidualBlock(channels[0], channels[1]),
            ResidualBlock(channels[1], channels[2]),
            ResidualBlock(channels[2], channels[3]),
            ResidualBlock(channels[3], channels[4]),
        ])

        # Nested decoder nodes:
        # X(i,j) concatenates X(i,0)...X(i,j-1) and upsampled X(i+1,j-1).
        self.nodes = nn.ModuleDict()

        for j in range(1, 5):
            for i in range(0, 5 - j):
                input_channels = j * channels[i] + channels[i + 1]
                output_channels = channels[i]

                self.nodes[f"x{i}_{j}"] = ResidualBlock(
                    input_channels,
                    output_channels,
                )

        self.output = nn.Conv2d(
            channels[0],
            num_classes,
            kernel_size=1,
        )

    @staticmethod
    def _upsample_to(x, reference):
        return F.interpolate(
            x,
            size=reference.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, x):
        nodes = {}

        # Encoder column.
        current = x

        for i, encoder_block in enumerate(self.encoder):
            features = encoder_block(current)
            nodes[(i, 0)] = features

            if i < 4:
                current = self.pool(features)

        # Nested decoder columns.
        for j in range(1, 5):
            for i in range(0, 5 - j):
                same_level_features = [
                    nodes[(i, k)]
                    for k in range(j)
                ]

                lower_level = nodes[(i + 1, j - 1)]
                lower_level = self._upsample_to(
                    lower_level,
                    same_level_features[0],
                )

                concatenated = torch.cat(
                    same_level_features + [lower_level],
                    dim=1,
                )

                nodes[(i, j)] = self.nodes[f"x{i}_{j}"](
                    concatenated
                )

        return self.output(nodes[(0, 4)])


# Alias for convenient imports.
ResidualUNetPP = ResidualUNetPlusPlus


import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.conv(x)


class Encoder(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        features = self.conv(x)
        downsampled = self.pool(features)

        return features, downsampled


class UNetEncoder(nn.Module):

    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()

        self.enc1 = Encoder(in_channels, base_channels)
        self.enc2 = Encoder(base_channels, base_channels * 2)
        self.enc3 = Encoder(base_channels * 2, base_channels * 4)
        self.enc4 = Encoder(base_channels * 4, base_channels * 8)

    def forward(self, x):

        f1, x = self.enc1(x)
        f2, x = self.enc2(x)
        f3, x = self.enc3(x)
        f4, x = self.enc4(x)

        return f1, f2, f3, f4, x


class Bottleneck(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x):

        return F.interpolate(
            x,
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )


class Decoder(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.upsample = Upsample()

        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)

        return x


class UNet(nn.Module):

    def __init__(
        self,
        in_channels=3,
        num_classes=4,
        base_channels=64
    ):
        super().__init__()

        b = base_channels

        self.encoder = UNetEncoder(in_channels, b)

        self.bottleneck = Bottleneck(b * 8, b * 16)

        self.dec4 = Decoder(b * 16, b * 8, b * 8)
        self.dec3 = Decoder(b * 8, b * 4, b * 4)
        self.dec2 = Decoder(b * 4, b * 2, b * 2)
        self.dec1 = Decoder(b * 2, b, b)

        self.output = nn.Conv2d(
            b,
            num_classes,
            kernel_size=1
        )

    def forward(self, x):

        f1, f2, f3, f4, x = self.encoder(x)

        x = self.bottleneck(x)

        x = self.dec4(x, f4)
        x = self.dec3(x, f3)
        x = self.dec2(x, f2)
        x = self.dec1(x, f1)

        return self.output(x)

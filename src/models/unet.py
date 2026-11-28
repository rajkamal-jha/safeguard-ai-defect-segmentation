
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels, residual=False):
        super().__init__()
        self.residual = residual

        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if not residual:
            layers.append(nn.GELU())              # original block, unchanged
        self.conv = nn.Sequential(*layers)

        if residual:
            self.shortcut = (
                nn.Identity() if in_channels == out_channels else
                nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                              nn.BatchNorm2d(out_channels))
            )
            self.act = nn.GELU()

    def forward(self, x):
        if self.residual:
            return self.act(self.conv(x) + self.shortcut(x))
        return self.conv(x)


class Encoder(nn.Module):

    def __init__(self, in_channels, out_channels, residual=False):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, residual)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        features = self.conv(x)
        downsampled = self.pool(features)

        return features, downsampled


class UNetEncoder(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, residual=False):
        super().__init__()
        self.enc1 = Encoder(in_channels, base_channels, residual)
        self.enc2 = Encoder(base_channels, base_channels * 2, residual)
        self.enc3 = Encoder(base_channels * 2, base_channels * 4, residual)
        self.enc4 = Encoder(base_channels * 4, base_channels * 8, residual)

    def forward(self, x):

        f1, x = self.enc1(x)
        f2, x = self.enc2(x)
        f3, x = self.enc3(x)
        f4, x = self.enc4(x)

        return f1, f2, f3, f4, x

class AttentionBlock(nn.Module):
    """Pre-norm transformer block with QK-norm and LayerScale, for training from scratch."""

    def __init__(self, dim, num_heads=8, mlp_ratio=4, dropout=0.1, layerscale_init=1e-3):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.LayerNorm(self.head_dim)      # QK-norm: scores can't grow quadratically
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim), nn.Dropout(dropout),
        )

        # LayerScale: block starts close to identity, attention is blended in gradually
        self.gamma1 = nn.Parameter(torch.full((dim,), layerscale_init))
        self.gamma2 = nn.Parameter(torch.full((dim,), layerscale_init))

    def forward(self, x):                                   # x: (B, N, C)
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)                # each (B, heads, N, head_dim)
        q, k = self.q_norm(q), self.k_norm(k)

        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).reshape(b, n, c)

        x = x + self.gamma1 * self.proj(out)
        x = x + self.gamma2 * self.mlp(self.norm2(x))
        return x

class Bottleneck(nn.Module):

    def __init__(self, in_channels, out_channels, residual=False, attention=False,
                 num_heads=8, dropout=0.1):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, residual)
        self.attention = AttentionBlock(out_channels, num_heads, dropout=dropout) if attention else None

    def forward(self, x):
        x = self.conv(x)
        if self.attention is not None:
            b, c, h, w = x.shape
            with torch.autocast(device_type=x.device.type, enabled=False):   # attention in fp32
                tokens = self.attention(x.float().flatten(2).transpose(1, 2))
            x = tokens.transpose(1, 2).reshape(b, c, h, w)
        return x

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

    def __init__(self, in_channels, skip_channels, out_channels, residual=False):
        super().__init__()
        self.upsample = Upsample()
        self.conv = DoubleConv(in_channels + skip_channels, out_channels, residual)

    def forward(self, x, skip):

        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)

        return x


class UNet(nn.Module):

    def __init__(self, in_channels=3, num_classes=4, base_channels=64,
                 residual=False, bottleneck_attention=False, normalize_input=False):
        super().__init__()
        b = base_channels

        self.normalize_input = normalize_input
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        self.encoder = UNetEncoder(in_channels, b, residual)
        self.bottleneck = Bottleneck(b * 8, b * 16, residual, attention=bottleneck_attention)

        self.dec4 = Decoder(b * 16, b * 8, b * 8, residual)
        self.dec3 = Decoder(b * 8, b * 4, b * 4, residual)
        self.dec2 = Decoder(b * 4, b * 2, b * 2, residual)
        self.dec1 = Decoder(b * 2, b, b, residual)

        self.output = nn.Conv2d(b, num_classes, kernel_size=1)

    def forward(self, x):
        if self.normalize_input:
            x = (x - self.mean) / self.std

        f1, f2, f3, f4, x = self.encoder(x)
        x = self.bottleneck(x)
        x = self.dec4(x, f4)
        x = self.dec3(x, f3)
        x = self.dec2(x, f2)
        x = self.dec1(x, f1)
        return self.output(x)

    def attention_parameters(self):
        return [] if self.bottleneck.attention is None else list(self.bottleneck.attention.parameters())

    def encoder_parameters(self):
        att = {id(p) for p in self.attention_parameters()}
        return [p for p in list(self.encoder.parameters()) + list(self.bottleneck.parameters())
                if id(p) not in att]

    def decoder_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith(("encoder.", "bottleneck."))]
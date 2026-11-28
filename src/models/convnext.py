import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    """3x3 (or kxk) convolution -> BatchNorm -> ReLU."""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class FPNDecoder(nn.Module):
    """
    Feature Pyramid Network decoder (semantic-FPN style).

    1. Lateral 1x1 convs project every encoder stage to the same width.
    2. Top-down pathway: each coarser map is upsampled and added to the
       finer one, so fine levels receive deep semantic information.
    3. A 3x3 conv smooths each pyramid level.
    4. Every level is reduced to `segmentation_channels`, upsampled to the
       finest resolution (1/4 of the input) and summed.
    """

    def __init__(self, in_channels, pyramid_channels=256,
                 segmentation_channels=128, dropout=0.1):
        super().__init__()

        self.lateral = nn.ModuleList([
            nn.Conv2d(c, pyramid_channels, kernel_size=1) for c in in_channels
        ])
        self.smooth = nn.ModuleList([
            ConvBNReLU(pyramid_channels, pyramid_channels) for _ in in_channels
        ])
        self.segmentation = nn.ModuleList([
            ConvBNReLU(pyramid_channels, segmentation_channels) for _ in in_channels
        ])
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, features):                        # fine -> coarse
        laterals = [conv(f) for conv, f in zip(self.lateral, features)]

        # Top-down pathway: coarse semantics flow into finer levels
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest"
            )

        pyramid = [conv(p) for conv, p in zip(self.smooth, laterals)]

        # Merge all levels at the finest resolution (1/4)
        size = pyramid[0].shape[-2:]
        merged = 0
        for conv, p in zip(self.segmentation, pyramid):
            merged = merged + F.interpolate(
                conv(p), size=size, mode="bilinear", align_corners=False
            )

        return self.dropout(merged)


class ConvNeXtFPN(nn.Module):
    """
    ConvNeXt encoder (timm) + FPN decoder for multi-label segmentation.

    ConvNeXt is a pure CNN modernised with transformer-era design choices:
    patchify stem (4x4, stride 4), 7x7 depthwise convolutions, LayerNorm,
    GELU and inverted-bottleneck blocks. No attention.

    Args:
        encoder_name: timm model name with pretraining tag.
            "convnext_tiny.fb_in1k" = ImageNet-1k weights, the same
            pretraining data as SegFormer's MiT-B2 (fair comparison).
        pretrained: download pretrained encoder weights. Use False when the
            weights come from a saved checkpoint (no download needed).
        drop_path_rate: stochastic depth inside ConvNeXt blocks.
        normalize_input: apply ImageNet mean/std inside the model
            (expects inputs in [0, 1]).

    Input:  (B, 3, H, W), H and W divisible by 32
    Output: (B, num_classes, H, W) logits. Predicted at 1/4 resolution,
            then bilinearly upsampled.
    """

    def __init__(self, encoder_name="convnext_tiny.fb_in1k", pretrained=True,
                 num_classes=4, pyramid_channels=256, segmentation_channels=128,
                 dropout=0.1, drop_path_rate=0.1, normalize_input=True, input_scale=1.0):
        super().__init__()

        self.encoder = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),        # strides 4, 8, 16, 32
            drop_path_rate=drop_path_rate,
        )
        in_channels = self.encoder.feature_info.channels()   # tiny: [96, 192, 384, 768]

        self.decoder = FPNDecoder(in_channels, pyramid_channels,
                                  segmentation_channels, dropout)
        self.head = nn.Conv2d(segmentation_channels, num_classes, kernel_size=1)

        self.normalize_input = normalize_input
        self.input_scale = float(input_scale)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
                             persistent=False)

    def forward(self, x):
        size = x.shape[-2:]
        if self.normalize_input:
            x = (x - self.mean) / self.std
        if self.input_scale != 1.0:
            x = F.interpolate(x, scale_factor=self.input_scale, mode="bilinear", align_corners=False)
        
        features = self.encoder(x)                       # 4 maps, fine -> coarse
        logits = self.head(self.decoder(features))       # (B, C, H/4, W/4)

        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

    def encoder_parameters(self):
        return list(self.encoder.parameters())

    def decoder_parameters(self):
        return list(self.decoder.parameters()) + list(self.head.parameters())

    def pretrained_info(self):
        """Which pretrained weights were loaded (tag, Hugging Face hub id)."""
        cfg = getattr(self.encoder, "pretrained_cfg", None) or {}
        return cfg.get("tag"), cfg.get("hf_hub_id")
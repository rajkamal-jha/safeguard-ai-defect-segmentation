import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class UNetPlusPlus(nn.Module):
    def __init__(self, encoder_name="resnet34", encoder_weights="imagenet",
                 num_classes=4, normalize_input=True):
        super().__init__()
        self.net = smp.UnetPlusPlus(encoder_name=encoder_name, encoder_weights=encoder_weights,
                                    in_channels=3, classes=num_classes)
        self.normalize_input = normalize_input
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        if self.normalize_input:
            x = (x - self.mean) / self.std
        return self.net(x)          # (B, 4, H, W), full resolution

    def encoder_parameters(self):
        return self.net.encoder.parameters()

    def decoder_parameters(self):
        return list(self.net.decoder.parameters()) + list(self.net.segmentation_head.parameters())

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import SegformerConfig, SegformerModel


class SegFormerSurfaceGuard(nn.Module):
    """
    MiT encoder + SegFormer all-MLP decoder.

    v2 changes
    ----------
    normalize_input : ImageNet mean/std applied inside forward(), so train,
                      validation and test always match. The dataset still
                      yields RGB in [0, 1].
    fuse_norm_act   : BatchNorm + ReLU after the fusion layer, as in the
                      original SegFormer head. Without it every decoder layer
                      is linear, so the whole decoder collapses into a single
                      linear map and decoder_dim has no effect on capacity.
    pretrained=False: builds the architecture from the named model's config
                      (B2), not SegformerConfig() defaults (which are B0).

    To evaluate checkpoints trained before v2:
        normalize_input=False, fuse_norm_act=False, decoder_dim=512
    """

    def __init__(
        self,
        model_name="nvidia/mit-b2",
        num_classes=4,
        decoder_dim=256,
        dropout=0.1,
        pretrained=True,
        freeze_encoder=False,
        normalize_input=True,
        fuse_norm_act=True,
        input_scale=1.0,
    ):
        super().__init__()

        # 1. MiT encoder
        if pretrained:
            self.encoder = SegformerModel.from_pretrained(
                model_name,
                output_hidden_states=True
            )
        else:
            config = SegformerConfig.from_pretrained(model_name)
            config.output_hidden_states = True
            self.encoder = SegformerModel(config)

        # 2. Input normalisation (non-persistent: not stored in checkpoints)
        self.normalize_input = bool(normalize_input)
        self.input_scale = float(input_scale)
        self.register_buffer(
            "pixel_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

        self.freeze_encoder = freeze_encoder

        hidden_sizes = self.encoder.config.hidden_sizes

        # 3. Linear projections for four encoder stages
        self.projections = nn.ModuleList([
            nn.Linear(channels, decoder_dim)
            for channels in hidden_sizes
        ])

        # 4. Multiscale feature fusion
        self.fuse_norm_act = bool(fuse_norm_act)
        self.fusion = nn.Linear(
            decoder_dim * 4,
            decoder_dim,
            bias=not self.fuse_norm_act,   # BatchNorm supplies the bias
        )
        if self.fuse_norm_act:
            self.fusion_norm = nn.BatchNorm2d(decoder_dim)
            self.fusion_act = nn.GELU()

        self.dropout = nn.Dropout(dropout)

        # 5. Segmentation head
        self.segmentation_head = nn.Conv2d(
            decoder_dim,
            num_classes,
            kernel_size=1
        )

        self.set_encoder_trainable(
            trainable=not freeze_encoder
        )

    def set_encoder_trainable(self, trainable=True):
        """
        trainable=True:  encoder and decoder are trainable.
        trainable=False: encoder is frozen; only decoder is trainable.
        """
        self.freeze_encoder = not trainable

        for param in self.encoder.parameters():
            param.requires_grad = trainable

    def encoder_parameters(self):
        return self.encoder.parameters()

    def decoder_parameters(self):
        """Everything that is not the encoder (projections, fusion, norm, head)."""
        encoder_ids = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in encoder_ids]

    def forward(self, x):

        input_size = x.shape[-2:]

        if self.normalize_input:
            x = (x - self.pixel_mean) / self.pixel_std

        if self.input_scale != 1.0:
            x = F.interpolate(x, scale_factor=self.input_scale,
                              mode="bilinear", align_corners=False)

        # 1. Extract multiscale features
        if self.freeze_encoder:
            with torch.no_grad():
                outputs = self.encoder(pixel_values=x)
        else:
            outputs = self.encoder(pixel_values=x)

        features = outputs.hidden_states

        target_size = features[0].shape[-2:]

        projected_features = []

        # 2. Project and resize all four feature maps
        for feature, projection in zip(features, self.projections):

            feature = feature.permute(0, 2, 3, 1)          # B, H, W, C
            feature = projection(feature)                  # B, H, W, D
            feature = feature.permute(0, 3, 1, 2)          # B, D, H, W

            if feature.shape[-2:] != target_size:
                feature = F.interpolate(
                    feature,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False
                )

            projected_features.append(feature)

        # 3. Concatenate four feature scales
        fused = torch.cat(projected_features, dim=1)

        # 4. Fuse channel representations
        fused = fused.permute(0, 2, 3, 1)
        fused = self.fusion(fused)
        fused = fused.permute(0, 3, 1, 2)

        if self.fuse_norm_act:
            fused = self.fusion_act(self.fusion_norm(fused))

        fused = self.dropout(fused)

        # 5. Predict defect masks
        logits = self.segmentation_head(fused)

        # 6. Restore original resolution
        logits = F.interpolate(
            logits,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

        return logits

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_encoder:
            self.encoder.eval()

        return self

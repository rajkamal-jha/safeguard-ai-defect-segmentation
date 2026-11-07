import torch
import torch.nn as nn



class MetricAwareLoss(nn.Module):
    def __init__(
        self,
        pos_weight,
        bce_weight=0.3,
        dice_weight=0.5,
        empty_fp_weight=0.19,
        empty_max_weight=0.01,
        threshold=0.5,
        smooth=1e-6
    ):
        super().__init__()

        self.register_buffer(
            "pos_weight",
            torch.as_tensor(
                pos_weight, dtype=torch.float32
            ).view(1, -1, 1, 1)
        )

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.empty_fp_weight = empty_fp_weight
        self.empty_max_weight = empty_max_weight
        self.threshold = threshold
        self.smooth = smooth

    def forward(self, logits, targets):
        targets = targets.float()
        logits = logits.float()

        probabilities = torch.sigmoid(logits)

        # 1. Weighted BCE
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight
        )

        dims = (2, 3)

        intersection = (probabilities * targets).sum(dim=dims)
        pred_pixels = probabilities.sum(dim=dims)
        target_pixels = targets.sum(dim=dims)

        positive_pairs = target_pixels > 0
        empty_pairs = ~positive_pairs

        # 2. Dice loss: positive image-class pairs only
        dice = (
            2 * intersection + self.smooth
        ) / (
            pred_pixels + target_pixels + self.smooth
        )

        if positive_pairs.any():
            dice_loss = 1 - dice[positive_pairs].mean()
        else:
            dice_loss = probabilities.sum() * 0.0

        # 3. Empty-FP loss: suppress total predicted area
        canvas_area = targets.shape[-2] * targets.shape[-1]
        fp_fraction = pred_pixels / canvas_area

        if empty_pairs.any():
            empty_fp_loss = fp_fraction[empty_pairs].mean()
        else:
            empty_fp_loss = probabilities.sum() * 0.0

        # 4. Empty-Max loss: suppress threshold-crossing predictions
        max_probabilities = probabilities.amax(dim=dims)

        if empty_pairs.any():
            empty_max_loss = torch.relu(
                max_probabilities[empty_pairs] - self.threshold
            ).mean()
        else:
            empty_max_loss = probabilities.sum() * 0.0

        # Combined objective
        total_loss = (
            self.bce_weight * bce
            + self.dice_weight * dice_loss
            + self.empty_fp_weight * empty_fp_loss
            + self.empty_max_weight * empty_max_loss
        )

        components = {
            "bce": bce.detach(),
            "dice": dice_loss.detach(),
            "empty_fp": empty_fp_loss.detach(),
            "empty_max": empty_max_loss.detach(),
            "total": total_loss.detach()
        }

        return total_loss, components

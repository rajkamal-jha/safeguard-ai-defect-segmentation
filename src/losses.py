import torch
import torch.nn as nn



class MetricAwareLoss(nn.Module):
    """v1 loss, kept so old runs can be reproduced."""

    component_names = ("bce", "dice", "empty_fp", "empty_max")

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


class SegPresenceLoss(nn.Module):
    """
    v2 loss (see surfaceguard_losses_explained.md, section 11).

        L = bce_weight      * BCE(pos_weight)
          + dice_weight     * class-balanced soft Dice on positive pairs
          + presence_weight * BCE on one presence logit per image-class pair

    presence logit = mean of the top-k pixel logits of that pair.
    """

    component_names = ("bce", "dice", "presence")

    def __init__(
        self,
        pos_weight=(3.0, 3.0, 2.0, 2.0),
        presence_pos_weight=(3.0, 6.0, 1.3, 2.4),
        bce_weight=0.2,
        dice_weight=0.6,
        presence_weight=0.2,
        presence_topk=16,
        smooth=1.0,
    ):
        super().__init__()

        self.register_buffer(
            "pos_weight",
            torch.as_tensor(pos_weight, dtype=torch.float32).view(1, -1, 1, 1)
        )
        self.register_buffer(
            "presence_pos_weight",
            torch.as_tensor(presence_pos_weight, dtype=torch.float32).view(1, -1)
        )

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.presence_weight = presence_weight
        self.presence_topk = int(presence_topk)
        self.smooth = smooth

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()

        # 1. Pixel BCE with moderate pos_weight
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight
        )

        # 2. Class-balanced soft Dice on positive pairs
        probabilities = torch.sigmoid(logits)
        dims = (2, 3)

        intersection = (probabilities * targets).sum(dim=dims)          # (B, C)
        pred_pixels = probabilities.sum(dim=dims)
        target_pixels = targets.sum(dim=dims)

        dice = (2 * intersection + self.smooth) / (
            pred_pixels + target_pixels + self.smooth
        )

        positive = target_pixels > 0                                     # (B, C)
        positive_f = positive.float()
        per_class_count = positive_f.sum(dim=0)                          # (C,)
        classes_present = per_class_count > 0

        if classes_present.any():
            per_class_dice = (
                (dice * positive_f).sum(dim=0)
                / per_class_count.clamp_min(1.0)
            )
            dice_loss = 1.0 - per_class_dice[classes_present].mean()
        else:
            dice_loss = logits.sum() * 0.0

        # 3. Pair-level presence from the top-k pixel logits
        flat_logits = logits.flatten(start_dim=2)                        # (B, C, H*W)
        k = min(self.presence_topk, flat_logits.shape[-1])
        presence_logit = flat_logits.topk(k, dim=-1).values.mean(dim=-1) # (B, C)

        presence = nn.functional.binary_cross_entropy_with_logits(
            presence_logit,
            positive_f,
            pos_weight=self.presence_pos_weight
        )

        total_loss = (
            self.bce_weight * bce
            + self.dice_weight * dice_loss
            + self.presence_weight * presence
        )

        components = {
            "bce": bce.detach(),
            "dice": dice_loss.detach(),
            "presence": presence.detach(),
            "total": total_loss.detach()
        }

        return total_loss, components



class HybridLoss(nn.Module):
    """
    v3 loss: v1's BCE + pooled soft Dice, with the empty-max term replaced
    by a top-k hinge on empty pairs. Empty-FP is dropped (redundant with BCE).

        L = bce_weight  * BCE(pos_weight)
          + dice_weight * soft Dice, averaged over all positive pairs (micro)
          + topk_weight * relu(mean of top-k probabilities - margin), empty pairs only
    """

    component_names = ("bce", "dice", "topk_empty")

    def __init__(
        self,
        pos_weight=(30.0, 30.0, 7.07, 9.77),
        bce_weight=0.2,
        dice_weight=0.6,
        topk_weight=0.2,
        topk=16,
        margin=0.4,
        smooth=1e-6,
    ):
        super().__init__()

        self.register_buffer(
            "pos_weight",
            torch.as_tensor(pos_weight, dtype=torch.float32).view(1, -1, 1, 1)
        )

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.topk_weight = topk_weight
        self.topk = int(topk)
        self.margin = margin
        self.smooth = smooth

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        probabilities = torch.sigmoid(logits)

        # 1. Weighted BCE (v1)
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight
        )

        # 2. Soft Dice on positive pairs, pooled over all of them (v1, micro)
        dims = (2, 3)
        intersection = (probabilities * targets).sum(dim=dims)      # (B, C)
        pred_pixels = probabilities.sum(dim=dims)
        target_pixels = targets.sum(dim=dims)

        positive_pairs = target_pixels > 0
        empty_pairs = ~positive_pairs

        dice = (2 * intersection + self.smooth) / (
            pred_pixels + target_pixels + self.smooth
        )

        if positive_pairs.any():
            dice_loss = 1 - dice[positive_pairs].mean()
        else:
            dice_loss = probabilities.sum() * 0.0

        # 3. Top-k hinge on empty pairs: push the k strongest pixels below the margin
        if empty_pairs.any():
            flat = probabilities.flatten(start_dim=2)                # (B, C, H*W)
            k = min(self.topk, flat.shape[-1])
            topk_mean = flat.topk(k, dim=-1).values.mean(dim=-1)     # (B, C)
            topk_loss = torch.relu(topk_mean[empty_pairs] - self.margin).mean()
        else:
            topk_loss = probabilities.sum() * 0.0

        total_loss = (
            self.bce_weight * bce
            + self.dice_weight * dice_loss
            + self.topk_weight * topk_loss
        )

        components = {
            "bce": bce.detach(),
            "dice": dice_loss.detach(),
            "topk_empty": topk_loss.detach(),
            "total": total_loss.detach(),
        }

        return total_loss, components
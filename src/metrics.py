
import torch


class CompetitionMetric:
    """
    Official SurfaceGuard competition metric.

    Score = 0.70 * ForegroundDice
          + 0.20 * FalsePositiveScore
          + 0.10 * EmptyAccuracy

    Evaluation is performed per image-class pair.
    """

    def __init__(
        self,
        class_names=None,
        threshold=0.5
    ):
        self.class_names = class_names or [
            "defect_a",
            "defect_b",
            "defect_c",
            "defect_d"
        ]

        self.threshold = threshold
        self.num_classes = len(self.class_names)

        self.reset()

    def reset(self):
        # Per-class accumulators, stored on CPU
        self.fg_dice_sum = torch.zeros(
            self.num_classes, dtype=torch.float64
        )
        self.fg_count = torch.zeros(
            self.num_classes, dtype=torch.long
        )

        self.fp_fraction_sum = torch.zeros(
            self.num_classes, dtype=torch.float64
        )
        self.empty_correct = torch.zeros(
            self.num_classes, dtype=torch.long
        )
        self.empty_count = torch.zeros(
            self.num_classes, dtype=torch.long
        )

    @torch.no_grad()
    def update(self, logits, targets):
        """
        Update metric statistics using one batch.

        logits:  (B, C, H, W), raw model outputs
        targets: (B, C, H, W), binary ground-truth masks
        """

        predictions = (
            torch.sigmoid(logits.float()) >= self.threshold
        )

        targets = targets >= 0.5

        # Pixel counts for every image-class pair
        dims = (2, 3)

        intersection = (
            predictions & targets
        ).sum(dim=dims)

        pred_pixels = predictions.sum(dim=dims)
        target_pixels = targets.sum(dim=dims)

        # Positive and empty image-class pairs
        positive = target_pixels > 0
        empty = ~positive

        # Foreground Dice: only positive pairs
        dice = (
            2.0 * intersection.float()
            / (pred_pixels + target_pixels).clamp_min(1)
        )

        self.fg_dice_sum += (
            dice * positive
        ).sum(dim=0).cpu().double()

        self.fg_count += positive.sum(dim=0).cpu()

        # False-positive fraction: only empty pairs
        canvas_area = targets.shape[-2] * targets.shape[-1]

        fp_fraction = pred_pixels.float() / canvas_area

        self.fp_fraction_sum += (
            fp_fraction * empty
        ).sum(dim=0).cpu().double()

        self.empty_count += empty.sum(dim=0).cpu()

        # Empty prediction accuracy
        correctly_empty = pred_pixels == 0

        self.empty_correct += (
            correctly_empty & empty
        ).sum(dim=0).cpu()

    def compute(self):
        """
        Calculate official competition score and
        per-class diagnostic metrics.
        """

        total_fg = self.fg_count.sum().item()
        total_empty = self.empty_count.sum().item()

        if total_fg == 0 or total_empty == 0:
            raise ValueError(
                "Validation set must contain both positive "
                "and empty image-class pairs."
            )

        # Global components: average over image-class pairs
        foreground_dice = (
            self.fg_dice_sum.sum().item() / total_fg
        )

        mean_fp_fraction = (
            self.fp_fraction_sum.sum().item() / total_empty
        )

        false_positive_score = 1.0 - mean_fp_fraction

        empty_accuracy = (
            self.empty_correct.sum().item() / total_empty
        )

        competition_score = (
            0.70 * foreground_dice
            + 0.20 * false_positive_score
            + 0.10 * empty_accuracy
        )

        # Per-class diagnostics
        per_class = {}

        for i, name in enumerate(self.class_names):

            fg = (
                self.fg_dice_sum[i].item()
                / self.fg_count[i].item()
                if self.fg_count[i] > 0
                else float("nan")
            )

            fp = (
                1.0 - (
                    self.fp_fraction_sum[i].item()
                    / self.empty_count[i].item()
                )
                if self.empty_count[i] > 0
                else float("nan")
            )

            ea = (
                self.empty_correct[i].item()
                / self.empty_count[i].item()
                if self.empty_count[i] > 0
                else float("nan")
            )

            per_class[name] = {
                "foreground_dice": fg,
                "false_positive_score": fp,
                "empty_accuracy": ea,
                "positive_pairs": self.fg_count[i].item(),
                "empty_pairs": self.empty_count[i].item()
            }

        return {
            "competition_score": competition_score,
            "foreground_dice": foreground_dice,
            "false_positive_score": false_positive_score,
            "empty_accuracy": empty_accuracy,
            "positive_pairs": total_fg,
            "empty_pairs": total_empty,
            "per_class": per_class
        }

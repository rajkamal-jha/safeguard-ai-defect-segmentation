
import torch


class CompetitionMetric:
    """
    SurfaceGuard metric, every reading of the Kaggle description.

    score_macro_binary  = 0.7 * mean_c(Dice_c) + 0.3 * mean_c(EA_c)
                          -> matched Kaggle (0.712 val vs 0.705 public); use this
                             to select checkpoints.
    competition_score   = 0.7 * Dice_micro + 0.2 * FP_area + 0.1 * EA_micro
                          (original reading, kept for comparison with old runs)

    Also reports, per class, predicted area / true area on positive pairs:
    > 1 means masks are too fat, < 1 too thin.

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

        # Area ratio on positive pairs
        self.pos_pred_pixels = torch.zeros(
            self.num_classes, dtype=torch.float64
        )
        self.pos_target_pixels = torch.zeros(
            self.num_classes, dtype=torch.float64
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

        # Predicted vs true area on positive pairs
        self.pos_pred_pixels += (
            pred_pixels * positive
        ).sum(dim=0).cpu().double()

        self.pos_target_pixels += (
            target_pixels * positive
        ).sum(dim=0).cpu().double()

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

        # Macro averages (each class counts 25%)
        def macro(values):
            values = [v for v in values if v == v]       # drop NaN
            return sum(values) / len(values) if values else float("nan")

        dice_c, ea_c, fpa_c = [], [], []
        for i in range(self.num_classes):
            pos = self.fg_count[i].item()
            emp = self.empty_count[i].item()
            dice_c.append(self.fg_dice_sum[i].item() / pos if pos else float("nan"))
            ea_c.append(self.empty_correct[i].item() / emp if emp else float("nan"))
            fpa_c.append(
                1.0 - self.fp_fraction_sum[i].item() / emp if emp else float("nan")
            )

        dice_macro = macro(dice_c)
        ea_macro = macro(ea_c)
        fp_area_macro = macro(fpa_c)

        score_micro_binary = 0.70 * foreground_dice + 0.30 * empty_accuracy
        score_macro_area = (
            0.70 * dice_macro + 0.20 * fp_area_macro + 0.10 * ea_macro
        )
        score_macro_binary = 0.70 * dice_macro + 0.30 * ea_macro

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

            target_area = self.pos_target_pixels[i].item()
            area_ratio = (
                self.pos_pred_pixels[i].item() / target_area
                if target_area > 0 else float("nan")
            )

            per_class[name] = {
                "foreground_dice": fg,
                "false_positive_score": fp,
                "empty_accuracy": ea,
                "area_ratio": area_ratio,
                "positive_pairs": self.fg_count[i].item(),
                "empty_pairs": self.empty_count[i].item()
            }

        return {
            "competition_score": competition_score,
            "score_micro_area": competition_score,
            "score_micro_binary": score_micro_binary,
            "score_macro_area": score_macro_area,
            "score_macro_binary": score_macro_binary,
            "dice_macro": dice_macro,
            "empty_accuracy_macro": ea_macro,
            "foreground_dice": foreground_dice,
            "false_positive_score": false_positive_score,
            "empty_accuracy": empty_accuracy,
            "positive_pairs": total_fg,
            "empty_pairs": total_empty,
            "per_class": per_class
        }

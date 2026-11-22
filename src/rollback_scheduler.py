
import copy
import math
import torch


def _to_cpu_tree(value):
    """Recursively copy optimizer state to CPU."""
    if torch.is_tensor(value):
        return value.detach().to(device="cpu", copy=True)

    if isinstance(value, dict):
        return {
            key: _to_cpu_tree(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [_to_cpu_tree(item) for item in value]

    if isinstance(value, tuple):
        return tuple(_to_cpu_tree(item) for item in value)

    return copy.deepcopy(value)


class RollbackLROnPlateau:
    """
    Restore the best model + optimizer state,
    then reduce the current learning rate.
    """

    def __init__(
        self,
        mode="max",
        factor=0.25,
        patience=3,
        threshold=1e-4,
        min_lr=1e-6,
        max_rollbacks=4,
        verbose=True
    ):
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")

        if not 0 < factor < 1:
            raise ValueError("factor must be between 0 and 1")

        if patience < 1 or max_rollbacks < 0:
            raise ValueError(
                "patience must be >= 1 and max_rollbacks >= 0"
            )

        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.threshold = threshold
        self.min_lr = min_lr
        self.max_rollbacks = max_rollbacks
        self.verbose = verbose

        self.best_metric = None
        self.bad_epochs = 0
        self.rollback_count = 0

        self.best_model_state = None
        self.best_optimizer_state = None
        self.best_scaler_state = None

    def _improved(self, value):
        if self.best_metric is None:
            return True

        if self.mode == "max":
            return value > self.best_metric + self.threshold

        return value < self.best_metric - self.threshold

    def _capture(self, model, optimizer, scaler=None):
        # Support wrapped models as well.
        model = model.module if hasattr(model, "module") else model

        # Model parameters and buffers are stored on CPU.
        self.best_model_state = {
            key: value.detach().to("cpu", copy=True)
            for key, value in model.state_dict().items()
        }

        # Store AdamW moments and other optimizer state on CPU.
        self.best_optimizer_state = _to_cpu_tree(
            optimizer.state_dict()
        )

        self.best_scaler_state = (
            copy.deepcopy(scaler.state_dict())
            if scaler is not None
            else None
        )

    @torch.no_grad()
    def _restore(self, model, optimizer, scaler=None):
        model = model.module if hasattr(model, "module") else model

        # Preserve the current LR instead of restoring the old LR.
        current_lrs = [
            group["lr"] for group in optimizer.param_groups
        ]

        model.load_state_dict(
            self.best_model_state,
            strict=True
        )

        optimizer.load_state_dict(
            self.best_optimizer_state
        )

        # Restore the reduced learning rate after loading optimizer state.
        for group, lr in zip(
            optimizer.param_groups,
            current_lrs
        ):
            group["lr"] = lr

        if (
            scaler is not None
            and self.best_scaler_state is not None
        ):
            scaler.load_state_dict(
                self.best_scaler_state
            )

    def step(
        self,
        metric,
        model,
        optimizer,
        scaler=None
    ):
        value = float(metric)

        if not math.isfinite(value):
            if self.verbose:
                print(
                    "Rollback scheduler: "
                    "non-finite metric ignored."
                )
            return False

        # New best result: capture a rollback point.
        if self._improved(value):
            self.best_metric = value
            self.bad_epochs = 0

            self._capture(
                model,
                optimizer,
                scaler
            )

            return False

        self.bad_epochs += 1

        if self.bad_epochs < self.patience:
            return False

        self.bad_epochs = 0

        if (
            self.best_model_state is None
            or self.rollback_count >= self.max_rollbacks
        ):
            return False

        old_lrs = [
            group["lr"] for group in optimizer.param_groups
        ]

        new_lrs = [
            max(self.min_lr, lr * self.factor)
            for lr in old_lrs
        ]

        if all(
            new == old
            for new, old in zip(new_lrs, old_lrs)
        ):
            if self.verbose:
                print(
                    "Rollback scheduler: minimum LR reached."
                )
            return False

        # Restore model, optimizer moments and AMP scaler.
        self._restore(
            model,
            optimizer,
            scaler
        )

        # Apply the reduced learning rate.
        for group, lr in zip(
            optimizer.param_groups,
            new_lrs
        ):
            group["lr"] = lr

        self.rollback_count += 1

        if self.verbose:
            print(
                f"Rollback {self.rollback_count}/"
                f"{self.max_rollbacks}: "
                f"restored best score "
                f"{self.best_metric:.6f}; "
                f"LR {[f'{lr:.2e}' for lr in new_lrs]}"
            )

        return True

    def state_dict(self):
        return {
            "mode": self.mode,
            "factor": self.factor,
            "patience": self.patience,
            "threshold": self.threshold,
            "min_lr": self.min_lr,
            "max_rollbacks": self.max_rollbacks,
            "best_metric": self.best_metric,
            "bad_epochs": self.bad_epochs,
            "rollback_count": self.rollback_count,
            "best_model_state": self.best_model_state,
            "best_optimizer_state": self.best_optimizer_state,
            "best_scaler_state": self.best_scaler_state,
        }

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, value)

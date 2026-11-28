import copy
import math

import torch


def _to_cpu(obj):
    """Deep copy of a (nested) state dict with every tensor moved to CPU."""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


class NaNGuard:
    """
    Protects a training run against NaN / inf.

    1. A batch with a non-finite loss is skipped (no backward, no optimizer step).
    2. If the model itself became non-finite (weights or BatchNorm buffers), or
       `patience` bad batches arrive in a row, the last best state (model,
       optimizer, GradScaler) is restored and every LR is multiplied by `lr_factor`.
    3. After `max_recoveries` restores, the run is stopped with a RuntimeError,
       so nothing broken is ever saved as a checkpoint.

    The best state is kept in CPU memory: call `snapshot()` whenever a new best
    checkpoint is saved.
    """

    def __init__(self, model, optimizer, scaler=None, patience=5,
                 max_recoveries=2, lr_factor=0.3):
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.patience = patience
        self.max_recoveries = max_recoveries
        self.lr_factor = lr_factor

        self.streak = 0          # consecutive non-finite batches
        self.skipped = 0         # total skipped batches
        self.recoveries = 0      # restores done so far
        self.best = None
        self.snapshot()          # initial state is the fallback until the first best

    def snapshot(self):
        """Store the current state as the restore point (call when a new best is saved)."""
        self.best = {
            "model": _to_cpu(self.model.state_dict()),
            "optimizer": _to_cpu(self.optimizer.state_dict()),
            "scaler": _to_cpu(self.scaler.state_dict()) if self.scaler is not None else None,
        }

    def model_is_finite(self):
        """True if every floating-point weight and buffer (incl. BatchNorm stats) is finite."""
        return all(
            torch.isfinite(t).all()
            for t in self.model.state_dict().values()
            if t.is_floating_point()
        )

    def check_loss(self, loss):
        """
        Call right after computing the loss, before backward.
        Returns True if the batch may be used; False if it must be skipped.
        """
        if torch.isfinite(loss).all():
            self.streak = 0
            return True

        self.skipped += 1
        self.streak += 1
        self.optimizer.zero_grad(set_to_none=True)

        if not self.model_is_finite():
            self.recover("model weights or BatchNorm buffers became non-finite")
        elif self.streak >= self.patience:
            self.recover(f"{self.streak} consecutive non-finite losses")
        return False

    def check_validation(self, val_loss):
        """
        Call after validation. Returns True if the epoch result can be used
        (best checkpoint, scheduler, early stopping); False if it was non-finite.
        """
        if math.isfinite(float(val_loss)) and self.model_is_finite():
            return True
        self.recover("non-finite validation loss")
        return False

    def recover(self, reason):
        self.recoveries += 1
        if self.recoveries > self.max_recoveries:
            raise RuntimeError(
                f"NaNGuard: {reason}. Recovery limit ({self.max_recoveries}) reached, "
                f"stopping the run. Last best checkpoint on disk is untouched."
            )

        current_lrs = [group["lr"] for group in self.optimizer.param_groups]

        self.model.load_state_dict(self.best["model"])
        self.optimizer.load_state_dict(self.best["optimizer"])      # moves state back to GPU
        if self.scaler is not None and self.best["scaler"] is not None:
            self.scaler.load_state_dict(self.best["scaler"])

        for group, lr in zip(self.optimizer.param_groups, current_lrs):
            group["lr"] = lr * self.lr_factor

        self.streak = 0
        print(
            f"NaNGuard: {reason} -> restored last best state, LR x{self.lr_factor} "
            f"({self.recoveries}/{self.max_recoveries} recoveries, {self.skipped} batches skipped)"
        )

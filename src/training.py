import time
import math
import csv
from pathlib import Path

import torch

from src.nan_guard import NaNGuard


def fit(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    metric,
    num_epochs=50,
    patience=24,
    stop_loss=None,
    scheduler=None,
    scheduler_type="none",
    device="cuda",
    use_amp=True,
    min_delta=1e-4,
    checkpoint_path="checkpoints/best_model.pth",
    history_path=None,
    latest_checkpoint_path=None,
    selection_metric="competition_score",
    monitor="loss",
    amp_dtype=torch.float16,
    grad_clip=None,
    rollback_start_epoch=0,
    nan_patience=5,
    nan_max_recoveries=2,
):
    """
    Train a segmentation model with a selectable, externally-created scheduler.

    Parameters
    ----------
    scheduler:
        Scheduler instance created by the caller. Pass None when scheduler_type
        is "none".
    scheduler_type:
        One of:
          - "none": no scheduler
          - "step": call scheduler.step() once per epoch
          - "reduce_on_plateau": call scheduler.step(val_loss)
          - "rollback": call scheduler.step(
                competition_score, model, optimizer, scaler=scaler
            )
          - "warmup_cosine": call scheduler.step() after EVERY batch
                (build it with make_warmup_cosine_scheduler below)
    selection_metric:
        Key of metric.compute() used to pick the best checkpoint.
        v2: "score_macro_binary" (the reading that matched Kaggle).
    monitor:
        "loss"  -> early stopping watches validation loss (v1 behaviour)
        "score" -> early stopping watches selection_metric
    amp_dtype:
        torch.float16 (default, needs GradScaler) or torch.bfloat16
        (same range as float32, no overflow, no GradScaler). Use bfloat16 on
        GPUs that support it (RTX 30/40, A100...); T4 needs float16.
    grad_clip:
        Max global gradient norm (e.g. 1.0). None disables clipping.
    rollback_start_epoch:
        Grace period: the rollback scheduler is not stepped until
        epoch > rollback_start_epoch (lets slow classes appear first).
    nan_patience, nan_max_recoveries:
        NaNGuard settings. Non-finite batches are skipped; after
        `nan_patience` bad batches in a row (or a broken model / non-finite
        validation loss) the last best state is restored with LR x0.3;
        after `nan_max_recoveries` restores the run stops.

    A rollback does not reset the early-stopping counter.

    The best inference checkpoint is saved before the scheduler is stepped.
    This ensures a rollback cannot cause an older restored model to be saved
    with the current epoch's validation metrics.
    """

    valid_scheduler_types = {
        "none",
        "step",
        "reduce_on_plateau",
        "rollback",
        "warmup_cosine",
    }

    if scheduler_type not in valid_scheduler_types:
        raise ValueError(
            f"Invalid scheduler_type={scheduler_type!r}. "
            f"Choose from {sorted(valid_scheduler_types)}."
        )

    if scheduler_type == "none" and scheduler is not None:
        raise ValueError(
            "scheduler_type='none' requires scheduler=None."
        )

    if scheduler_type != "none" and scheduler is None:
        raise ValueError(
            f"scheduler_type={scheduler_type!r} requires a scheduler instance."
        )

    if scheduler_type == "reduce_on_plateau" and not isinstance(
        scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
    ):
        raise TypeError(
            "scheduler_type='reduce_on_plateau' requires "
            "torch.optim.lr_scheduler.ReduceLROnPlateau."
        )

    if scheduler_type == "step" and not isinstance(
        scheduler, torch.optim.lr_scheduler.StepLR
    ):
        raise TypeError(
            "scheduler_type='step' requires torch.optim.lr_scheduler.StepLR."
        )

    if monitor not in {"loss", "score"}:
        raise ValueError("monitor must be 'loss' or 'score'.")

    component_names = list(getattr(
        criterion,
        "component_names",
        ("bce", "dice", "empty_fp", "empty_max"),
    ))

    if num_epochs < 1:
        raise ValueError("num_epochs must be at least 1.")

    if patience < 1:
        raise ValueError("patience must be at least 1.")

    if len(train_loader) == 0:
        raise ValueError("train_loader is empty.")

    if len(val_loader) == 0:
        raise ValueError("val_loader is empty.")

    device = torch.device(device)
    model.to(device)

    amp_enabled = bool(use_amp and device.type == "cuda")

    if amp_enabled and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        print("WARNING: bfloat16 not supported on this GPU, falling back to float16.")
        amp_dtype = torch.float16

    # GradScaler is only needed for float16 (tiny range -> gradient underflow).
    # With bfloat16 it is disabled and scale/step/update simply pass through.
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=amp_enabled and amp_dtype == torch.float16,
    )

    guard = NaNGuard(
        model,
        optimizer,
        scaler,
        patience=nan_patience,
        max_recoveries=nan_max_recoveries,
    )

    print(
        f"AMP: {'off' if not amp_enabled else str(amp_dtype).replace('torch.', '')} | "
        f"GradScaler: {'on' if scaler.is_enabled() else 'off'} | "
        f"Grad clip: {grad_clip} | Rollback grace: {rollback_start_epoch} epochs | "
        f"NaNGuard: patience {nan_patience}, max recoveries {nan_max_recoveries}"
    )

    history = []

    best_score = float("-inf")
    best_val_loss = float("inf")
    best_monitor = float("-inf") if monitor == "score" else float("inf")
    patience_counter = 0
    best_epoch = 0

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if history_path is None:
        history_path = checkpoint_path.with_name(
            f"{checkpoint_path.stem}_history.csv"
        )
    else:
        history_path = Path(history_path)

    history_path.parent.mkdir(parents=True, exist_ok=True)

    # Optional recovery checkpoint. This is separate from the inference-ready
    # best checkpoint and can contain optimizer/scheduler/scaler state.
    if latest_checkpoint_path is not None:
        latest_checkpoint_path = Path(latest_checkpoint_path)
        latest_checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    def atomic_save(payload, path):
        temp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temp_path)
        temp_path.replace(path)

    def save_history_csv(rows, path):
        if not rows:
            return

        temp_path = path.with_suffix(path.suffix + ".tmp")

        with open(temp_path, "w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(rows)

        temp_path.replace(path)

    def get_model_state_cpu():
        # Clone tensors so later optimizer updates cannot mutate the snapshot.
        base_model = model.module if hasattr(model, "module") else model
        return {
            key: value.detach().cpu().clone()
            for key, value in base_model.state_dict().items()
        }

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()

        # ==========================================
        # 1. TRAINING
        # ==========================================

        model.train()

        train_loss_sum = 0.0
        train_components = {name: 0.0 for name in component_names}

        train_samples = 0
        train_start = time.time()

        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            batch_size = images.size(0)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ):
                logits = model(images)
                loss, components = criterion(logits, masks)

            # NaNGuard: skip non-finite batches; restores / stops if needed
            if not guard.check_loss(loss):
                continue

            scaler.scale(loss).backward()

            if grad_clip is not None:
                scaler.unscale_(optimizer)            # no-op when the scaler is off (bf16)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            scaler.step(optimizer)
            scaler.update()

            # Per-batch schedule (warmup + cosine)
            if scheduler_type == "warmup_cosine":
                scheduler.step()

            train_loss_sum += loss.item() * batch_size

            for name in train_components:
                train_components[name] += (
                    components[name].item() * batch_size
                )

            train_samples += batch_size

        if train_samples == 0:
            raise RuntimeError("Every training batch in this epoch was non-finite.")

        train_loss = train_loss_sum / train_samples

        for name in train_components:
            train_components[name] /= train_samples

        train_time = time.time() - train_start

        # ==========================================
        # 2. VALIDATION
        # ==========================================

        model.eval()
        metric.reset()

        val_loss_sum = 0.0
        val_components = {name: 0.0 for name in component_names}

        val_samples = 0
        val_start = time.time()

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                batch_size = images.size(0)

                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ):
                    logits = model(images)
                    loss, components = criterion(logits, masks)

                val_loss_sum += loss.item() * batch_size

                for name in val_components:
                    val_components[name] += (
                        components[name].item() * batch_size
                    )

                val_samples += batch_size

                metric.update(logits, masks)

        val_loss = val_loss_sum / val_samples

        for name in val_components:
            val_components[name] /= val_samples

        val_time = time.time() - val_start

        # NaNGuard: a non-finite validation epoch is never used for the best
        # checkpoint, early stopping or the scheduler. The last best state is
        # restored instead (or the run stops after too many recoveries).
        if not guard.check_validation(val_loss):
            print(
                f"\nEpoch [{epoch}/{num_epochs}] skipped: non-finite validation "
                f"(train loss {train_loss:.5f})."
            )
            continue

        # ==========================================
        # 3. EVALUATION METRICS
        # ==========================================

        results = metric.compute()
        competition_score = float(results["competition_score"])
        selection_value = float(results[selection_metric])
        per_class = results["per_class"]

        valid_dice = [
            values["foreground_dice"]
            for values in per_class.values()
            if math.isfinite(values["foreground_dice"])
        ]

        macro_dice = (
            sum(valid_dice) / len(valid_dice)
            if valid_dice
            else float("nan")
        )

        # ==========================================
        # 4. BEST CHECKPOINT
        # ==========================================

        # Save the exact model that produced this epoch's metrics BEFORE
        # allowing a rollback scheduler to restore an earlier model.
        is_best = selection_value > best_score

        if is_best:
            best_score = selection_value
            best_epoch = epoch

            atomic_save(
                {
                    "epoch": epoch,
                    "model_state_dict": get_model_state_cpu(),
                    "val_loss": val_loss,
                    "competition_score": competition_score,
                    "selection_metric": selection_metric,
                    "selection_value": selection_value,
                    "metrics": results,
                },
                checkpoint_path,
            )

            # NaNGuard restore point = this best state
            guard.snapshot()

        # ==========================================
        # 5. EARLY STOPPING
        # ==========================================

        best_val_loss = min(best_val_loss, val_loss)

        if monitor == "score":
            improved = selection_value > best_monitor + min_delta
            monitor_value = selection_value
        else:
            improved = val_loss < best_monitor - min_delta
            monitor_value = val_loss

        if improved:
            best_monitor = monitor_value
            patience_counter = 0
        else:
            patience_counter += 1

        # ==========================================
        # 6. LEARNING RATE SCHEDULER
        # ==========================================

        rollback_triggered = False

        if scheduler_type == "rollback" and epoch > rollback_start_epoch:
            rollback_triggered = bool(
                scheduler.step(
                    selection_value,
                    model,
                    optimizer,
                    scaler=scaler,
                )
            )

        elif scheduler_type == "reduce_on_plateau":
            scheduler.step(selection_value if monitor == "score" else val_loss)
            
        elif scheduler_type == "step":
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        decoder_lr = optimizer.param_groups[-1]["lr"]

        # ==========================================
        # 7. EPOCH REPORT
        # ==========================================

        epoch_time = time.time() - epoch_start

        print("\n" + "=" * 75)
        print(f"Epoch [{epoch}/{num_epochs}]")
        print("=" * 75)

        print(
            f"Train Loss: {train_loss:.5f} | "
            f"Val Loss: {val_loss:.5f}"
        )

        print("Train Components: " + ", ".join(
            f"{name}={value:.4f}" for name, value in train_components.items()
        ))
        print("Val Components:   " + ", ".join(
            f"{name}={value:.4f}" for name, value in val_components.items()
        ))

        print("-" * 75)

        print(
            f"Macro-binary (Kaggle): {results['score_macro_binary']:.5f} | "
            f"Dice macro: {results['dice_macro']:.4f} | "
            f"EA macro: {results['empty_accuracy_macro']:.4f}"
        )

        print(
            f"Other readings | micro_area {competition_score:.5f} | "
            f"micro_binary {results['score_micro_binary']:.5f} | "
            f"macro_area {results['score_macro_area']:.5f}"
        )

        print("-" * 75)
        print("Per-class performance:")

        for name, values in per_class.items():
            print(
                f"{name:12s} | "
                f"Dice: {values['foreground_dice']:.4f} | "
                f"Empty Acc: {values['empty_accuracy']:.4f} | "
                f"Area ratio: {values['area_ratio']:.2f}"
            )

        print("-" * 75)

        print(
            f"LR encoder/decoder: {current_lr:.2e} / {decoder_lr:.2e} | "
            f"Best {selection_metric}: {best_score:.5f} (Epoch {best_epoch})"
        )

        if scheduler_type == "rollback" and epoch <= rollback_start_epoch:
            print(f"Rollback Scheduler: grace period ({epoch}/{rollback_start_epoch})")
        elif scheduler_type == "rollback":
            print(
                f"Rollback Scheduler: "
                f"{scheduler.rollback_count}/{scheduler.max_rollbacks} used | "
                f"Bad epochs: {scheduler.bad_epochs}/{scheduler.patience}"
                f"{' | ROLLBACK APPLIED' if rollback_triggered else ''}"
            )
        elif scheduler_type == "reduce_on_plateau":
            print(
                f"Scheduler: ReduceLROnPlateau | "
                f"Bad epochs: {scheduler.num_bad_epochs}"
            )
        elif scheduler_type == "step":
            print(
                f"Scheduler: StepLR | "
                f"Step count: {scheduler.last_epoch}"
            )
        elif scheduler_type == "warmup_cosine":
            print("Scheduler: warmup + cosine (per batch)")
        else:
            print("Scheduler: Disabled")

        print(
            f"Early Stopping: {patience_counter}/{patience} | "
            f"{'Best checkpoint saved' if is_best else 'No new best checkpoint'}"
        )

        if guard.skipped or guard.recoveries:
            print(
                f"NaNGuard: {guard.skipped} batches skipped | "
                f"{guard.recoveries}/{guard.max_recoveries} recoveries"
            )

        print(
            f"Train Time: {train_time:.1f}s | "
            f"Val Time: {val_time:.1f}s | "
            f"Total: {epoch_time:.1f}s"
        )

        # ==========================================
        # 8. STORE HISTORY
        # ==========================================

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"train_{k}": v for k, v in train_components.items()},
            **{f"val_{k}": v for k, v in val_components.items()},
            "score_macro_binary": results["score_macro_binary"],
            "dice_macro": results["dice_macro"],
            "empty_accuracy_macro": results["empty_accuracy_macro"],
            "score_micro_binary": results["score_micro_binary"],
            "score_macro_area": results["score_macro_area"],
            "competition_score": competition_score,
            "foreground_dice": results["foreground_dice"],
            "macro_dice": macro_dice,
            "false_positive_score": results["false_positive_score"],
            "empty_accuracy": results["empty_accuracy"],
            "learning_rate": current_lr,
            "decoder_learning_rate": decoder_lr,
            "train_time": train_time,
            "val_time": val_time,
            "epoch_time": epoch_time,
            "best_score_so_far": best_score,
            "best_epoch_so_far": best_epoch,
            "early_stopping_counter": patience_counter,
            "rollback_triggered": rollback_triggered,
            "rollback_count": (
                scheduler.rollback_count
                if scheduler_type == "rollback"
                else 0
            ),
            "nan_skipped_batches": guard.skipped,
            "nan_recoveries": guard.recoveries,
        }

        for class_name, values in per_class.items():
            epoch_record[
                f"{class_name}_foreground_dice"
            ] = values["foreground_dice"]
            epoch_record[
                f"{class_name}_false_positive_score"
            ] = values["false_positive_score"]
            epoch_record[
                f"{class_name}_empty_accuracy"
            ] = values["empty_accuracy"]
            epoch_record[
                f"{class_name}_area_ratio"
            ] = values["area_ratio"]

        history.append(epoch_record)
        save_history_csv(history, history_path)

        # Optional recovery snapshot, separate from the best inference model.
        if latest_checkpoint_path is not None:
            scheduler_state = (
                scheduler.state_dict()
                if scheduler is not None
                and hasattr(scheduler, "state_dict")
                else None
            )

            atomic_save(
                {
                    "epoch": epoch,
                    "model_state_dict": get_model_state_cpu(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler_state,
                    "scaler_state_dict": scaler.state_dict(),
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "patience_counter": patience_counter,
                    "history": history,
                    "metrics": results,
                },
                latest_checkpoint_path,
            )

        # ==========================================
        # 9. STOPPING CONDITIONS
        # ==========================================

        if stop_loss is not None and val_loss <= stop_loss:
            print(
                f"\nStopping: validation loss reached target "
                f"({val_loss:.5f} <= {stop_loss:.5f})."
            )
            break

        if patience_counter >= patience:
            watched = selection_metric if monitor == "score" else "validation loss"
            print(
                f"\nEarly stopping: {watched} did not "
                f"improve for {patience} epochs."
            )
            break

    # ==========================================
    # FINAL SUMMARY
    # ==========================================

    print("\n" + "=" * 75)
    print("TRAINING COMPLETED")
    print("=" * 75)

    print(f"Best Epoch: {best_epoch}")
    print(f"Best {selection_metric}: {best_score:.5f}")
    print(f"Best Validation Loss: {best_val_loss:.5f}")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"History CSV: {history_path}")

    if latest_checkpoint_path is not None:
        print(f"Latest checkpoint: {latest_checkpoint_path}")

    return history


def make_warmup_cosine_scheduler(
    optimizer,
    steps_per_epoch,
    num_epochs,
    warmup_epochs=1,
    min_lr_ratio=0.01,
):
    """
    Linear warmup from ~0 to each group's base LR over `warmup_epochs`, then
    cosine decay to base LR * min_lr_ratio at the end of `num_epochs`.
    Every parameter group follows the same curve, so the encoder/decoder LR
    ratio stays fixed. Call scheduler.step() once per batch.
    """
    total_steps = steps_per_epoch * num_epochs
    warmup_steps = max(1, steps_per_epoch * warmup_epochs)

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(progress, 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (
            1.0 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
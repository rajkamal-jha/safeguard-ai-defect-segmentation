import time
import math
import csv
from pathlib import Path

import torch


def fit(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    metric,
    num_epochs=50,
    patience=10,
    stop_loss=None,
    scheduler=None,
    device="cuda",
    use_amp=True,
    min_delta=1e-4,
    checkpoint_path="checkpoints/best_model.pth",
    history_path=None,
    latest_checkpoint_path=None
):
    device = torch.device(device)
    model.to(device)

    amp_enabled = use_amp and device.type == "cuda"

    scaler = torch.amp.GradScaler(
        device.type,
        enabled=amp_enabled
    )

    history = []

    best_score = float("-inf")
    best_val_loss = float("inf")
    patience_counter = 0
    best_epoch = 0

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if history_path is None:
        history_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_history.csv")
    else:
        history_path = Path(history_path)

    if latest_checkpoint_path is None:
        latest_checkpoint_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_latest.pth")
    else:
        latest_checkpoint_path = Path(latest_checkpoint_path)

    history_path.parent.mkdir(parents=True, exist_ok=True)
    latest_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    def atomic_save(payload, path):
        temp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temp_path)
        temp_path.replace(path)

    def save_history_csv(rows, path):
        if not rows:
            return
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with open(temp_path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        temp_path.replace(path)

    for epoch in range(1, num_epochs + 1):

        epoch_start = time.time()

        # ==========================================
        # 1. TRAINING
        # ==========================================

        model.train()

        train_loss_sum = 0.0
        train_components = {
            "bce": 0.0,
            "dice": 0.0,
            "empty_fp": 0.0,
            "empty_max": 0.0
        }

        train_samples = 0
        train_start = time.time()

        for images, masks in train_loader:

            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            batch_size = images.size(0)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):
                logits = model(images)
                loss, components = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.item() * batch_size

            for name in train_components:
                train_components[name] += (
                    components[name].item() * batch_size
                )

            train_samples += batch_size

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
        val_components = {
            "bce": 0.0,
            "dice": 0.0,
            "empty_fp": 0.0,
            "empty_max": 0.0
        }

        val_samples = 0
        val_start = time.time()

        with torch.no_grad():

            for images, masks in val_loader:

                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                batch_size = images.size(0)

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled
                ):
                    logits = model(images)
                    loss, components = criterion(logits, masks)

                val_loss_sum += loss.item() * batch_size

                for name in val_components:
                    val_components[name] += (
                        components[name].item() * batch_size
                    )

                val_samples += batch_size

                # Accumulate competition metric
                metric.update(logits, masks)

        val_loss = val_loss_sum / val_samples

        for name in val_components:
            val_components[name] /= val_samples

        val_time = time.time() - val_start

        # ==========================================
        # 3. EVALUATION METRICS
        # ==========================================

        results = metric.compute()

        competition_score = results["competition_score"]

        per_class = results["per_class"]

        valid_dice = [
            values["foreground_dice"]
            for values in per_class.values()
            if math.isfinite(values["foreground_dice"])
        ]

        macro_dice = (
            sum(valid_dice) / len(valid_dice)
            if valid_dice else float("nan")
        )

        # ==========================================
        # 4. LEARNING RATE SCHEDULER
        # ==========================================

        if scheduler is not None:

            if isinstance(
                scheduler,
                torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step(val_loss)

            else:
                scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        # ==========================================
        # 5. BEST CHECKPOINT
        # ==========================================

        is_best = competition_score > best_score

        if is_best:

            best_score = competition_score
            best_epoch = epoch

            atomic_save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "scaler_state_dict": scaler.state_dict(),
                    "val_loss": val_loss,
                    "competition_score": competition_score,
                    "metrics": results
                },
                checkpoint_path
            )

        # ==========================================
        # 6. EARLY STOPPING
        # ==========================================

        if val_loss < best_val_loss - min_delta:

            best_val_loss = val_loss
            patience_counter = 0

        else:
            patience_counter += 1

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

        print(
            f"Train Components: "
            f"BCE={train_components['bce']:.4f}, "
            f"Dice={train_components['dice']:.4f}, "
            f"Empty-FP={train_components['empty_fp']:.4f}, "
            f"Empty-Max={train_components['empty_max']:.4f}"
        )

        print(
            f"Val Components:   "
            f"BCE={val_components['bce']:.4f}, "
            f"Dice={val_components['dice']:.4f}, "
            f"Empty-FP={val_components['empty_fp']:.4f}, "
            f"Empty-Max={val_components['empty_max']:.4f}"
        )

        print("-" * 75)

        print(
            f"Competition Score: {competition_score:.5f} | "
            f"Foreground Dice: {results['foreground_dice']:.5f} | "
            f"Macro Dice: {macro_dice:.5f}"
        )

        print(
            f"False Positive Score: "
            f"{results['false_positive_score']:.5f} | "
            f"Empty Accuracy: {results['empty_accuracy']:.5f}"
        )

        print("-" * 75)
        print("Per-class performance:")

        for name, values in per_class.items():

            print(
                f"{name:12s} | "
                f"Dice: {values['foreground_dice']:.4f} | "
                f"FP: {values['false_positive_score']:.4f} | "
                f"Empty Acc: {values['empty_accuracy']:.4f}"
            )

        print("-" * 75)

        print(
            f"LR: {current_lr:.2e} | "
            f"Best Score: {best_score:.5f} (Epoch {best_epoch})"
        )

        print(
            f"Early Stopping: {patience_counter}/{patience} | "
            f"{'Best checkpoint saved' if is_best else 'No new best checkpoint'}"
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
            "train_bce": train_components["bce"],
            "train_dice": train_components["dice"],
            "train_empty_fp": train_components["empty_fp"],
            "train_empty_max": train_components["empty_max"],
            
            "val_bce": val_components["bce"],
            "val_dice": val_components["dice"],
            "val_empty_fp": val_components["empty_fp"],
            "val_empty_max": val_components["empty_max"],
            "competition_score": competition_score,
            "foreground_dice": results["foreground_dice"],
            "macro_dice": macro_dice,
            "false_positive_score": results["false_positive_score"],
            "empty_accuracy": results["empty_accuracy"],
            "learning_rate": current_lr,
            "train_time": train_time,
            "val_time": val_time,
            "epoch_time": epoch_time,
            "best_score_so_far": best_score,
            "best_epoch_so_far": best_epoch,
            "early_stopping_counter": patience_counter
        }

        for class_name, values in per_class.items():
            epoch_record[f"{class_name}_foreground_dice"] = values["foreground_dice"]
            epoch_record[f"{class_name}_false_positive_score"] = values["false_positive_score"]
            epoch_record[f"{class_name}_empty_accuracy"] = values["empty_accuracy"]

        history.append(epoch_record)
        save_history_csv(history, history_path)

        # Latest completed epoch: recovery snapshot, separate from best model.
        atomic_save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "scaler_state_dict": scaler.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "patience_counter": patience_counter,
                "history": history,
                "metrics": results
            },
            latest_checkpoint_path
        )

        # Stop if validation loss reaches the target
        if stop_loss is not None and val_loss <= stop_loss:
            print(
                f"\nStopping: validation loss reached "
                f"target ({val_loss:.5f} <= {stop_loss:.5f})."
            )
            break

        # Stop if validation loss stops improving
        if patience_counter >= patience:
            print(
                f"\nEarly stopping: validation loss did not "
                f"improve for {patience} epochs."
            )
            break

    # ==============================================
    # FINAL SUMMARY
    # ==============================================

    print("\n" + "=" * 75)
    print("TRAINING COMPLETED")
    print("=" * 75)

    print(f"Best Epoch: {best_epoch}")
    print(f"Best Competition Score: {best_score:.5f}")
    print(f"Best Validation Loss: {best_val_loss:.5f}")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Latest checkpoint: {latest_checkpoint_path}")
    print(f"History CSV: {history_path}")

    return history
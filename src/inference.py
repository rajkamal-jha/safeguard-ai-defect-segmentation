
import numpy as np
import torch

from pathlib import Path
from tqdm.auto import tqdm


def load_model(model, checkpoint_path, device):
    """
    Load an inference-ready best-model checkpoint.
    """
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    state_dict = checkpoint["model_state_dict"]

    # Support checkpoints saved using DataParallel/DDP.
    if state_dict and all(
        key.startswith("module.") for key in state_dict
    ):
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    epoch = checkpoint.get("epoch", "unknown")
    score = checkpoint.get("competition_score")

    print(f"Loaded checkpoint from epoch: {epoch}")

    if score is not None:
        print(f"Validation score: {score:.5f}")

    return model


def _forward_probabilities(model, images, device, use_amp=True):
    """
    Run one forward pass and return float32 probabilities.

    AMP is used for the model forward pass on CUDA.
    Sigmoid and subsequent probability operations use float32.
    """
    amp_enabled = bool(use_amp and device.type == "cuda")

    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=amp_enabled,
    ):
        logits = model(images)

    return torch.sigmoid(logits.float())


@torch.inference_mode()
def predict(
    model,
    dataloader,
    device,
    use_amp=True,
    tta="none",
    output_path=None,
):
    """
    Predict segmentation probabilities with optional TTA.

    Parameters
    ----------
    tta:
        "none"       : original image only
        "horizontal" : original + horizontal flip
        "four"       : original + horizontal + vertical + both flips

    output_path:
        None:
            Return a CPU float32 tensor containing all predictions.

        Path or str:
            Write predictions batch-by-batch to a disk-backed
            float32 NumPy .npy file and return its memmap.

    Returns
    -------
    predictions:
        CPU float32 tensor, or float32 NumPy memmap.

        Shape: (N, C, H, W)

    image_ids:
        Image IDs in dataloader order.
    """

    valid_tta_modes = {"none", "horizontal", "four"}

    if tta not in valid_tta_modes:
        raise ValueError(
            f"Invalid tta={tta!r}. "
            f"Choose from {sorted(valid_tta_modes)}."
        )

    device = torch.device(device)
    model.eval()

    # In-memory mode
    all_probabilities = []

    # Disk-backed mode
    predictions = None
    expected_images = None

    if output_path is not None:
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not hasattr(dataloader.dataset, "__len__"):
            raise ValueError(
                "Disk-backed inference requires a dataset with __len__."
            )

        expected_images = len(dataloader.dataset)

    all_image_ids = []
    write_index = 0

    for images, image_ids in tqdm(
        dataloader,
        desc=f"Inference (TTA: {tta})",
    ):

        images = images.to(
            device,
            non_blocking=True,
        )

        # --------------------------------------
        # 1. Original prediction
        # --------------------------------------

        probabilities = _forward_probabilities(
            model,
            images,
            device,
            use_amp,
        )

        # --------------------------------------
        # 2. Horizontal flip
        # --------------------------------------

        if tta in {"horizontal", "four"}:

            flipped = torch.flip(
                images,
                dims=(-1,),
            )

            flipped_probabilities = _forward_probabilities(
                model,
                flipped,
                device,
                use_amp,
            )

            flipped_probabilities = torch.flip(
                flipped_probabilities,
                dims=(-1,),
            )

            probabilities.add_(flipped_probabilities)

            del flipped, flipped_probabilities

        # --------------------------------------
        # 3. Vertical flip
        # --------------------------------------

        if tta == "four":

            flipped = torch.flip(
                images,
                dims=(-2,),
            )

            flipped_probabilities = _forward_probabilities(
                model,
                flipped,
                device,
                use_amp,
            )

            flipped_probabilities = torch.flip(
                flipped_probabilities,
                dims=(-2,),
            )

            probabilities.add_(flipped_probabilities)

            del flipped, flipped_probabilities

            # ----------------------------------
            # 4. Horizontal + vertical flip
            # ----------------------------------

            flipped = torch.flip(
                images,
                dims=(-2, -1),
            )

            flipped_probabilities = _forward_probabilities(
                model,
                flipped,
                device,
                use_amp,
            )

            flipped_probabilities = torch.flip(
                flipped_probabilities,
                dims=(-2, -1),
            )

            probabilities.add_(flipped_probabilities)

            del flipped, flipped_probabilities

        # --------------------------------------
        # 5. Average probabilities
        # --------------------------------------

        divisor = {
            "none": 1,
            "horizontal": 2,
            "four": 4,
        }[tta]

        probabilities.div_(divisor)

        # Ensure output is float32.
        probabilities = probabilities.float()

        batch_size = probabilities.shape[0]

        # --------------------------------------
        # 6. Save predictions
        # --------------------------------------

        if output_path is None:

            # Original in-memory behaviour
            all_probabilities.append(
                probabilities.cpu()
            )

        else:

            # Initialize disk-backed array after
            # obtaining the first output shape.
            if predictions is None:

                num_classes = probabilities.shape[1]
                height = probabilities.shape[2]
                width = probabilities.shape[3]

                predictions = np.lib.format.open_memmap(
                    output_path,
                    mode="w+",
                    dtype=np.float32,
                    shape=(
                        expected_images,
                        num_classes,
                        height,
                        width,
                    ),
                )

            end_index = write_index + batch_size

            if end_index > expected_images:
                raise RuntimeError(
                    "More predictions produced than dataset images."
                )

            predictions[
                write_index:end_index
            ] = probabilities.cpu().numpy()

        write_index += batch_size
        all_image_ids.extend(list(image_ids))

        del images, probabilities

    # ------------------------------------------
    # 7. Validate inference completion
    # ------------------------------------------

    if write_index == 0:
        raise ValueError(
            "The inference dataloader produced no batches."
        )

    if expected_images is not None and write_index != expected_images:
        raise RuntimeError(
            f"Incomplete inference: produced {write_index} "
            f"predictions for {expected_images} images."
        )

    if output_path is None:

        all_probabilities = torch.cat(
            all_probabilities,
            dim=0,
        )

        return all_probabilities, all_image_ids

    predictions.flush()

    return predictions, all_image_ids

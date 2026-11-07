
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def load_model(model, checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"Loaded checkpoint from epoch: {checkpoint['epoch']}")
    print(
        f"Validation score: "
        f"{checkpoint['competition_score']:.5f}"
    )

    return model


@torch.inference_mode()
def predict(model, dataloader, device, use_amp=True):

    model.eval()

    all_probabilities = []
    all_image_ids = []

    for images, image_ids in tqdm(dataloader, desc="Inference"):

        images = images.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(use_amp and device.type == "cuda")
        ):
            logits = model(images)

        probabilities = torch.sigmoid(logits.float())

        all_probabilities.append(
            probabilities.cpu()
        )
        all_image_ids.extend(image_ids)

    all_probabilities = torch.cat(all_probabilities, dim=0)

    return all_probabilities, all_image_ids

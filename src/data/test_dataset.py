
import torch
from torch.utils.data import Dataset

from .preprocessing import load_image


class TestSurfaceDefectDataset(Dataset):

    def __init__(self, image_ids, image_dir):
        self.image_ids = list(image_ids)
        self.image_dir = image_dir

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]

        image_path = self.image_dir / f"{image_id}.jpg"
        image = load_image(image_path)

        # Convert HWC to CHW for PyTorch
        image = torch.from_numpy(
            image.transpose(2, 0, 1)
        ).float()

        return image, image_id

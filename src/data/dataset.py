import torch
from torch.utils.data import Dataset

from .preprocessing import load_image, create_mask


class SurfaceDefectDataset(Dataset):

    def __init__(self, image_ids, dataframe, image_dir, transform=None):
        self.image_ids = list(image_ids)
        self.image_dir = image_dir
        self.transform = transform

        # Pre-index annotations by image_id
        self.annotations = {
            image_id: group
            for image_id, group in dataframe.groupby("image_id", sort=False)
        }

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]

        annotations = self.annotations[image_id]

        image_path = self.image_dir / f"{image_id}.jpg"

        image = load_image(image_path)
        mask = create_mask(annotations)

        if self.transform is not None:
            transformed = self.transform(
                image=image,
                mask=mask
            )
            image = transformed["image"]
            mask = transformed["mask"]

        image = torch.from_numpy(
            image.transpose(2, 0, 1)
        ).float()

        mask = torch.from_numpy(
            mask.transpose(2, 0, 1)
        ).float()

        return image, mask
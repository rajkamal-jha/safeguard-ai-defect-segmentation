from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from utils import decode_rle


class SurfaceAnomalyDataset(Dataset):
    HEIGHT, WIDTH = 128, 800

    CLASSES = [
        "defect_a",
        "defect_b",
        "defect_c",
        "defect_d",
    ]

    def __init__(self, dataframe, image_dir):
        self.df = dataframe
        self.image_dir = Path(image_dir)

        self.image_ids = dataframe["image_id"].unique()

        self.grouped = {
            image_id: group.set_index("defect_type")
            for image_id, group in dataframe.groupby("image_id")
        }

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        matches = list(self.image_dir.glob(f"{image_id}.*"))

        if not matches:
            raise FileNotFoundError(
                f"Image not found: {image_id} in {self.image_dir.resolve()}"
            )

        image = cv2.imread(str(matches[0]), cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError(f"Cannot read image: {matches[0]}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0

        rows = self.grouped[image_id]

        masks = []
        for defect in self.CLASSES:
            # Each image is expected to have one annotation row per defect class.
            rle = rows.loc[defect, "mask_rle"]
            masks.append(
                decode_rle(rle, height=self.HEIGHT, width=self.WIDTH)
            )

        masks = np.stack(masks, axis=0)

        image = torch.from_numpy(image.transpose(2, 0, 1))
        masks = torch.from_numpy(masks.astype(np.float32))

        return image, masks

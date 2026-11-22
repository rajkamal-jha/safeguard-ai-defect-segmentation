import cv2
import numpy as np
import pandas as pd


def decode_rle(rle, height=128, width=800):
    mask = np.zeros(height * width, dtype=np.uint8)

    if pd.isna(rle) or not str(rle).strip():
        return mask.reshape(height, width, order="F")

    values = np.array(str(rle).split(), dtype=np.int64)

    starts = values[0::2] - 1
    lengths = values[1::2]

    for start, length in zip(starts, lengths):
        mask[start:start + length] = 1

    return mask.reshape(height, width, order="F")


def load_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(image_path)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0

    return image


def create_mask(image_annotations):
    masks = []

    for defect in ["defect_a", "defect_b", "defect_c", "defect_d"]:
        rle = image_annotations.loc[
            image_annotations["defect_type"] == defect,
            "mask_rle"
        ]

        masks.append(decode_rle(rle.iloc[0]))

    return np.stack(masks, axis=-1).astype(np.float32)
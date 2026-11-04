import numpy as np
import pandas as pd

HEIGHT = 128
WIDTH = 800


def decode_rle(rle, height=HEIGHT, width=WIDTH):
    """Decode a run-length encoded mask into a (height, width) array."""
    mask = np.zeros(height * width, dtype=np.uint8)

    if pd.isna(rle) or not str(rle).strip():
        return mask.reshape((height, width), order="F")

    values = np.asarray(str(rle).split(), dtype=int)

    starts = values[0::2] - 1
    lengths = values[1::2]

    for start, length in zip(starts, lengths):
        mask[start:start + length] = 1

    return mask.reshape((height, width), order="F")

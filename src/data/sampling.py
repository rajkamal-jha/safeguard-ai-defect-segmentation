import numpy as np
import pandas as pd

CLASS_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]


def image_class_presence(dataframe):
    """Bool DataFrame (index = image_id, one column per class): is the class present?"""
    has_mask = (
        dataframe["mask_rle"].fillna("").astype(str).str.strip().str.len() > 0
    )
    presence = (
        dataframe.assign(has_mask=has_mask)
        .pivot_table(index="image_id", columns="defect_type",
                     values="has_mask", aggfunc="max")
        .reindex(columns=CLASS_NAMES)
        .fillna(False)
        .astype(bool)
    )
    return presence


def oversample_ids(train_ids, dataframe, factors):
    """
    Repeat each training image by the largest factor among the classes it
    contains, e.g. factors={"defect_a": 2, "defect_b": 4}.

    Only use on TRAINING ids. Validation must never be oversampled.
    """
    train_ids = np.asarray(train_ids)
    if not factors:
        return train_ids

    presence = image_class_presence(dataframe).reindex(train_ids)
    repeats = np.ones(len(train_ids), dtype=np.int64)

    for class_name, factor in factors.items():
        repeats = np.maximum(
            repeats,
            np.where(presence[class_name].to_numpy(), int(factor), 1)
        )

    return np.repeat(train_ids, repeats)

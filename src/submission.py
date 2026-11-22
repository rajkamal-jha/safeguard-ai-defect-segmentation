
import cv2
import numpy as np
import pandas as pd


def remove_small_components(binary_mask, min_area):
    """Remove 8-connected components smaller than min_area pixels."""
    binary_mask = np.ascontiguousarray(binary_mask, dtype=np.uint8)

    if min_area <= 0 or not binary_mask.any():
        return binary_mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )

    keep = np.zeros(num_labels, dtype=np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area

    return keep[labels]


def encode_rle(mask):
    pixels = np.asarray(mask).flatten(order="F")

    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1

    runs[1::2] -= runs[::2]

    if len(runs) == 0:
        return " "

    return " ".join(map(str, runs))


def create_submission(
    probabilities,
    image_ids,
    sample_submission,
    thresholds=0.5,
    min_areas=0
):
    """
    Convert model probabilities into the required
    competition submission format.

    thresholds: one value or four per-class values
    min_areas:  one value or four per-class values; connected
                components smaller than this are removed
    """

    class_names = [
        "defect_a",
        "defect_b",
        "defect_c",
        "defect_d"
    ]

    if isinstance(thresholds, (int, float)):
        thresholds = [thresholds] * len(class_names)

    if isinstance(min_areas, (int, float)):
        min_areas = [int(min_areas)] * len(class_names)

    if len(thresholds) != len(class_names) or len(min_areas) != len(class_names):
        raise ValueError("Provide one value or exactly four per-class values.")

    predictions = {}

    for index, image_id in enumerate(image_ids):

        for class_idx, class_name in enumerate(class_names):

            mask = (
                np.asarray(probabilities[index, class_idx])
                >= thresholds[class_idx]
            ).astype(np.uint8)

            mask = remove_small_components(mask, min_areas[class_idx])

            predictions[(image_id, class_name)] = encode_rle(mask)

    submission = sample_submission.copy()

    submission["mask_rle"] = [
        predictions[(row.image_id, row.defect_type)]
        for row in submission.itertuples()
    ]

    return submission


def validate_submission(submission, sample_submission):

    assert submission.shape == sample_submission.shape
    assert submission.columns.tolist() == sample_submission.columns.tolist()

    assert submission["ID"].equals(sample_submission["ID"])
    assert submission["image_id"].equals(sample_submission["image_id"])
    assert submission["defect_type"].equals(sample_submission["defect_type"])

    assert submission["mask_rle"].notna().all()

    # Empty masks must contain exactly one space
    assert (submission["mask_rle"] == " ").any()

    empty_count = (submission["mask_rle"] == " ").sum()

    print("Empty predictions:", empty_count)
    print("Submission validation passed!")
    print("Rows:", len(submission))
    print("Unique images:", submission["image_id"].nunique())
    print("Classes:", submission["defect_type"].nunique())

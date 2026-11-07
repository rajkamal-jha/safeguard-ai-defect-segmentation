
import numpy as np
import pandas as pd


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
    thresholds=0.5
):
    """
    Convert model probabilities into the required
    competition submission format.
    """

    class_names = [
        "defect_a",
        "defect_b",
        "defect_c",
        "defect_d"
    ]

    if isinstance(thresholds, (int, float)):
        thresholds = [thresholds] * len(class_names)

    predictions = {}

    for index, image_id in enumerate(image_ids):

        for class_idx, class_name in enumerate(class_names):

            mask = (
                probabilities[index, class_idx].numpy()
                >= thresholds[class_idx]
            ).astype(np.uint8)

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

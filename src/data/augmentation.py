import albumentations as A


def get_train_transforms():

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),

        A.Rotate(
            limit=10,
            p=0.5,
            border_mode=0,
            fill=0,
            fill_mask=0
        ),

        A.RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.15,
            p=0.4
        )
    ])


def get_val_transforms():
    return A.Compose([])
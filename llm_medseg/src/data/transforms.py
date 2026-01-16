import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_transforms(img_size: int, train: bool = True) -> A.Compose:
    if train:
        return A.Compose(
            [
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=30, p=0.5),
                A.ColorJitter(p=0.5),
                A.RandomScale(scale_limit=0.2, p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
                A.Normalize(),
                ToTensorV2(),
            ]
        )
    return A.Compose([A.Resize(img_size, img_size), A.Normalize(), ToTensorV2()])

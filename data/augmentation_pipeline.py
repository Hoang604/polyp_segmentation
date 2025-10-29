import albumentations as A
import cv2


def get_augmentation_pipeline():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),

        A.Affine(
            scale=(0.9, 1.1),
            translate_percent=(-0.0625, 0.0625),
            rotate=(-45, 45),
            p=0.7,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0
        ),


        A.Affine(),

        A.ElasticTransform(
            p=0.5,
            alpha=120,
            sigma=120 * 0.05,
            border_mode=cv2.BORDER_CONSTANT,
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST
        ),


        A.Perspective(scale=(0.05, 0.1), p=0.5),

        A.RandomBrightnessContrast(p=0.7),

    ], p=1.0)

import os
import cv2
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class PolypDataset(Dataset):
    """
    Dataset for full-image training with on-the-fly resizing and augmentation.
    This implementation preserves the aspect ratio of the images.
    """

    def __init__(self, image_ids, data_dir, train_size, mode='train'):
        """
        Args:
            image_ids (list): A list of original image IDs (e.g., '1.jpg', '2.png').
            data_dir (str): Path to the raw data directory containing 'images' and 'masks' folders.
            train_size (int): The final size (height and width) of the square images and masks after resizing and padding.
            mode (str): 'train' for training with augmentations, 'val' for validation without augmentations.
        """
        self.image_ids = [x for x in image_ids if not x.startswith(
            '174') and not x.startswith('227')]

        self.data_dir = data_dir
        self.train_size = train_size
        self.mode = mode

        self.images_dir = os.path.join(data_dir, 'images')
        self.masks_dir = os.path.join(data_dir, 'masks')

        # Define transformations
        if self.mode == 'train':
            self.transform = A.Compose([
                A.LongestMaxSize(max_size=train_size,
                                 interpolation=cv2.INTER_LINEAR),
                A.PadIfNeeded(min_height=train_size, min_width=train_size,
                              border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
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
                A.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        elif self.mode == 'val':
            self.transform = A.Compose([
                A.LongestMaxSize(max_size=train_size,
                                 interpolation=cv2.INTER_LINEAR),
                A.PadIfNeeded(min_height=train_size, min_width=train_size,
                              border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
                A.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            raise ValueError(
                f"Invalid mode: {self.mode}. Choose 'train' or 'val'.")

        print(
            f"Dataset initialized in '{self.mode}' mode. Total images: {len(self.image_ids)}")

    def __len__(self):
        """Returns the total number of images in the dataset."""
        return len(self.image_ids)

    def __getitem__(self, idx):
        """
        Loads an image and its mask, resizes with padding, and applies augmentations.
        """
        img_id = self.image_ids[idx]
        img_path = os.path.join(self.images_dir, img_id)
        mask_path = os.path.join(self.masks_dir, img_id)

        # Load image and mask
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Apply transformations
        if self.transform:
            processed = self.transform(image=image, mask=mask)
            image = processed['image']
            mask = processed['mask']

        # Ensure mask is binary and has a channel dimension
        mask = (mask > 0.5).float().unsqueeze(0)

        return image, mask

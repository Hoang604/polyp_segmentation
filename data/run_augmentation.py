# run_augmentation.py

import os
import cv2
import glob
from tqdm import tqdm

import config
from augmentation_pipeline import get_augmentation_pipeline


def create_dirs(*dirs):
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)


def main():
    print("Start augmentation proccess...")
    create_dirs(config.AUGMENTED_IMAGE_DIR, config.AUGMENTED_MASK_DIR)

    image_paths = sorted(glob.glob(os.path.join(config.IMAGE_DIR, "*.jpg")))
    mask_paths = sorted(glob.glob(os.path.join(config.MASK_DIR, "*.jpg")))

    pipeline = get_augmentation_pipeline()

    for i in range(config.NUM_AUGMENTATIONS_PER_IMAGE):
        print(
            f"\n--- Start the {i+1}/{config.NUM_AUGMENTATIONS_PER_IMAGE} augmentation---")

        for img_path, mask_path in tqdm(zip(image_paths, mask_paths), total=len(image_paths)):
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            augmented = pipeline(image=image, mask=mask)
            aug_image = augmented['image']
            aug_mask = augmented['mask']

            base_filename = os.path.basename(img_path).split('.')[0]
            new_filename = f"{base_filename}_aug_{i+1}.jpg"

            save_image_path = os.path.join(
                config.AUGMENTED_IMAGE_DIR, new_filename)
            save_mask_path = os.path.join(
                config.AUGMENTED_MASK_DIR, new_filename)

            cv2.imwrite(save_image_path, cv2.cvtColor(
                aug_image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(save_mask_path, aug_mask)

    print("\nAugmentation process complete!")
    print(
        f"Augmented data save at: {os.path.dirname(config.AUGMENTED_IMAGE_DIR)}")


if __name__ == "__main__":
    main()

import os
import cv2
import yaml
from tqdm import tqdm
from data.dataset import PolypDataset
from src.utils.image_list import get_image_names


def main():
    # Load the training configuration
    with open('configs/train_config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Get the list of training images
    train_ids = get_image_names(os.path.join(config['raw_data_dir'], 'images'))

    # Create the dataset
    dataset = PolypDataset(
        image_ids=train_ids,
        data_dir=config['raw_data_dir'],
        train_size=config['train_size'],
        mode='train'
    )

    print("Starting dataset integrity check...")
    for i in tqdm(range(len(dataset))):
        try:
            # Access the dataset item to trigger loading and processing
            _ = dataset[i]
        except Exception as e:
            print(f"Error processing image index {i}, ID: {dataset.image_ids[i]}")
            print(f"Error details: {e}")
            # Continue to the next image
            pass

    print("Dataset integrity check finished.")


if __name__ == '__main__':
    main()
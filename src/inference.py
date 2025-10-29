import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# Import project-specific functions
from src.utils.config_loader import load_config
from src.utils.prediction import predict_image, predict_raw_mask, predict_mask
from src.utils.eval_functions import Fmeasure_calu
from src.models.pranet import PraNet_V2, PVT_PraNet_V2
from src.find_best_threshold import find_best_threshold


def get_model_path(config, get_bg: bool = False):
    """Determines the model checkpoint path based on the config."""
    if get_bg and config.get('bg_run_timestamp', None) == None:
        print('No bg_model specify')
        return None
    if not get_bg:
        run_timestamp = str(config['run_timestamp'])
    else:
        run_timestamp = str(config['bg_run_timestamp'])
    checkpoint_dir = os.path.join('outputs', 'checkpoints', run_timestamp)
    model_to_load = config['fold']

    if isinstance(model_to_load, str) and model_to_load == 'production':
        model_filename = 'best_model_full.pth'
        print("Inference mode: Production model")
    elif isinstance(model_to_load, int):
        model_filename = f"best_model_fold_{model_to_load}.pth"
        print(f"Inference mode: Fold {model_to_load} model")
    else:
        raise ValueError(
            f"Invalid value for 'fold' in config: '{model_to_load}'. Must be an integer or 'production'.")

    model_path = os.path.join(checkpoint_dir, model_filename)
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Error: Model checkpoint not found at {model_path}")
    return model_path


def setup_model(model_name, checkpoint_path, device):
    """Initializes the main segmentation model architecture and loads weights."""
    if model_name == 'PraNet_V2':
        model = PraNet_V2(num_class=1)
    elif model_name == 'PVT_PraNet_V2':
        model = PVT_PraNet_V2(num_class=1)
    else:
        raise ValueError(f"Model '{model_name}' not supported.")

    # model.load_state_dict(torch.load(
    #     checkpoint_path, map_location=device, weights_only=False)['model_state_dict'])

    model.load_state_dict(torch.load(
        checkpoint_path, map_location=device, weights_only=True))

    model.to(device)
    model.eval()
    print(f"Main model '{model_name}' loaded from {checkpoint_path}")
    return model


def predict_and_save(model, config, device):
    """Runs inference on all images in the input dir and saves the masks."""

    input_dir = config['input_dir']
    output_dir = os.path.join(
        config['output_dir'], str(config['run_timestamp']))
    os.makedirs(output_dir, exist_ok=True)
    image_files = [f for f in os.listdir(
        input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_files:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(image_files)} images to process.")
    threshold = config.get('prediction_threshold', 0.5)
    inference_strategy = config.get('inference_strategy', 'classical')

    if inference_strategy == 'dynamic_resize':
        print("Running inference with 'dynamic_resize' strategy...")
        for image_name in tqdm(image_files, desc="Processing images"):
            image_path = os.path.join(input_dir, image_name)
            binary_mask = predict_mask(
                model=model, image_path=image_path, device=device, threshold=threshold)
            base_name = os.path.splitext(image_name)[0]
            output_path = os.path.join(output_dir, f"{base_name}.png")
            cv2.imwrite(output_path, binary_mask)

    else:
        print("Running inference with 'classical' resize strategy...")
        train_size = config['train_size']
        for image_name in tqdm(image_files, desc="Processing images"):
            image_path = os.path.join(input_dir, image_name)
            binary_mask = predict_image(
                model=model, image_path=image_path, train_size=train_size, device=device, threshold=threshold)
            base_name = os.path.splitext(image_name)[0]
            output_path = os.path.join(output_dir, f"{base_name}.png")
            cv2.imwrite(output_path, binary_mask)

    print(f"Inference complete. Results saved to {output_dir}")


def main():
    """Main function to run inference based on a configuration file."""
    try:
        config = load_config("configs/inference_config.yaml")
        if not config:
            return

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

        # Load main segmentation model
        model_path = get_model_path(config)
        main_model = setup_model(config['model_name'], model_path, device)

        # --- Task Execution ---
        if config.get('task') == 'optimize_threshold':
            find_best_threshold(main_model, config, device)
        else:
            predict_and_save(main_model, config, device)

    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}")
        return


if __name__ == '__main__':
    main()

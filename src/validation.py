import os
import cv2
import numpy as np
from tqdm import tqdm
from src.utils.prediction import predict_image, predict_mask
from src.losses.loss import IoU_np
from src.inference import setup_model
import torch
from src.utils.config_loader import load_config


def get_model_path(config):
    """Determines the model checkpoint path based on the config."""
    run_timestamp = str(config['run_timestamp'])
    checkpoint_dir = os.path.join('outputs', 'checkpoints', run_timestamp)
    model_filename = "best_model_full.pth"
    # model_filename = "latest_checkpoint.pth"

    model_path = os.path.join(checkpoint_dir, model_filename)
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Error: Model checkpoint not found at {model_path}")
    return model_path


def validation(model, config, device):
    """Runs Validation on all images in the validation dir and saves the masks, and prints average IoU."""

    validation_dir = config['validation_dir']
    images_dir = os.path.join(validation_dir, 'images')
    masks_dir = os.path.join(validation_dir, 'masks')

    output_dir = os.path.join(
        config['validation_output_dir'], str(config['run_timestamp']))
    os.makedirs(output_dir, exist_ok=True)
    image_files = [f for f in os.listdir(
        images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_files:
        print(f"No images found in {images_dir}")
        return

    print(f"Found {len(image_files)} images to process.")
    threshold = config.get('prediction_threshold', 0.5)
    validation_strategy = config.get('validation_strategy', 'classical')

    iou_list = []

    if validation_strategy == 'dynamic_resize':
        print("Running validation with 'dynamic_resize' strategy...")
        for image_name in tqdm(image_files, desc="Processing images"):
            image_path = os.path.join(images_dir, image_name)
            binary_mask = predict_mask(
                model=model, image_path=image_path, device=device, threshold=threshold)
            ground_truth_path = os.path.join(masks_dir, image_name)
            ground_truth_mask = cv2.imread(
                ground_truth_path, cv2.IMREAD_GRAYSCALE)
            if ground_truth_mask is None:
                print(
                    f"Warning: Ground truth mask not found for {image_name}, skipping.")
                continue
            normalized_gt = ground_truth_mask / 255.0
            iou = IoU_np(binary_mask / 255.0, normalized_gt)
            iou_list.append(iou)
            # print(f"Image: {image_name} - IoU: {iou:.4f}")

            # Prepare side-by-side visualization
            original_image = cv2.imread(image_path)
            if original_image is None:
                print(f"Warning: Could not read image at {image_path}")
                continue

            # Resize all to match prediction mask size
            pred_height, pred_width = binary_mask.shape
            original_image = cv2.resize(
                original_image, (pred_width, pred_height))
            gt_mask_display = cv2.resize(
                ground_truth_mask, (pred_width, pred_height))

            # Convert masks to 3-channel for visualization
            pred_mask_bgr = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
            gt_mask_bgr = cv2.cvtColor(gt_mask_display, cv2.COLOR_GRAY2BGR)

            # Separator
            height, width, channels = original_image.shape
            separator_width = 10
            white_separator = np.full(
                (height, separator_width, 3), 255, dtype=np.uint8)

            # Concatenate: Original | Ground Truth | Prediction
            comparison_img = np.concatenate(
                [original_image, white_separator, gt_mask_bgr, white_separator, pred_mask_bgr], axis=1)

            cv2.putText(comparison_img, f"IoU: {iou:.4f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

            base_name = os.path.splitext(image_name)[0]
            output_path = os.path.join(
                output_dir, f"{base_name}_comparison.png")
            cv2.imwrite(output_path, comparison_img)
            # input()

    else:
        print("Running Validation with 'classical' resize strategy...")
        train_size = config['train_size']
        for image_name in tqdm(image_files, desc="Processing images"):
            image_path = os.path.join(images_dir, image_name)
            binary_mask = predict_image(
                model=model, image_path=image_path, train_size=train_size, device=device, threshold=threshold)
            ground_truth_path = os.path.join(masks_dir, image_name)
            ground_truth_mask = cv2.imread(
                ground_truth_path, cv2.IMREAD_GRAYSCALE)
            if ground_truth_mask is None:
                print(
                    f"Warning: Ground truth mask not found for {image_name}, skipping.")
                continue
            normalized_gt = ground_truth_mask / 255.0
            iou = IoU_np(binary_mask / 255.0, normalized_gt)
            iou_list.append(iou)
            # print(f"Image: {image_name} - IoU: {iou:.4f}")

            # Prepare side-by-side visualization
            original_image = cv2.imread(image_path)
            if original_image is None:
                print(f"Warning: Could not read image at {image_path}")
                continue

            # Resize all to match prediction mask size
            pred_height, pred_width = binary_mask.shape
            original_image = cv2.resize(
                original_image, (pred_width, pred_height))
            gt_mask_display = cv2.resize(
                ground_truth_mask, (pred_width, pred_height))

            # Convert masks to 3-channel for visualization
            pred_mask_bgr = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
            gt_mask_bgr = cv2.cvtColor(gt_mask_display, cv2.COLOR_GRAY2BGR)

            # Separator
            height, width, channels = original_image.shape
            separator_width = 10
            white_separator = np.full(
                (height, separator_width, 3), 255, dtype=np.uint8)

            # Concatenate: Original | Ground Truth | Prediction
            comparison_img = np.concatenate(
                [original_image, white_separator, gt_mask_bgr, white_separator, pred_mask_bgr], axis=1)

            cv2.putText(comparison_img, f"IoU: {iou:.4f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

            base_name = os.path.splitext(image_name)[0]
            output_path = os.path.join(
                output_dir, f"{base_name}_comparison.png")
            cv2.imwrite(output_path, comparison_img)
            # input()

    print(f"Validation complete. Results saved to {output_dir}")
    if iou_list:
        avg_iou = np.mean(iou_list)
        print(f"Average IoU over {len(iou_list)} images: {avg_iou:.4f}")
    else:
        print("No IoU scores were calculated.")


def main():
    """Main function to run validation based on a configuration file."""
    try:
        config = load_config("configs/validation_config.yaml")
        if not config:
            return

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

        model_path = get_model_path(config)
        main_model = setup_model(config['model_name'], model_path, device)

        validation(main_model, config, device)

    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}")
        return


if __name__ == '__main__':
    main()

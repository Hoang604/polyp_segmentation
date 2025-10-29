import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.utils.prediction import predict_raw_mask
from src.utils.eval_functions import Fmeasure_calu


def find_best_threshold(model, config, device):
    """Finds the best IoU threshold on the validation set, with caching."""
    print("Starting threshold optimization...")

    # Setup paths for validation set and caching
    val_path = config.get('validation_set')
    if not val_path or not os.path.exists(val_path):
        raise FileNotFoundError(
            f"Validation set path not found or invalid: {val_path}")

    image_dir = os.path.join(val_path, 'images')
    mask_dir = os.path.join(val_path, 'masks')
    image_files = sorted([f for f in os.listdir(
        image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    # Define cache directories
    run_timestamp = str(config['run_timestamp'])
    gt_cache_dir = os.path.join('outputs', 'cache', 'ground_truths')
    pred_cache_dir = os.path.join(
        'outputs', 'cache', 'raw_predictions', run_timestamp)
    save_low_iou_dir = os.path.join(
        'outputs', 'cache', 'low_ious', run_timestamp)
    os.makedirs(gt_cache_dir, exist_ok=True)
    os.makedirs(pred_cache_dir, exist_ok=True)

    print(f"Found {len(image_files)} validation images.")

    # Load or Generate Ground Truths ---
    ground_truths = []
    use_cached_gts = len(os.listdir(gt_cache_dir)) == len(image_files)

    if use_cached_gts:
        print(f"Loading cached ground truths from {gt_cache_dir}")
        for image_name in tqdm(image_files, desc="Loading Ground Truths"):
            gt_path = os.path.join(
                gt_cache_dir, f"{os.path.splitext(image_name)[0]}.npy")
            ground_truths.append(np.load(gt_path))
    else:
        print("Generating and caching ground truths...")
        for image_name in tqdm(image_files, desc="Generating Ground Truths"):
            mask_path = os.path.join(mask_dir, image_name)
            gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if gt_mask is None:
                print(
                    f"Warning: Ground truth mask not found for {image_name}, skipping.")
                continue

            normalized_gt = gt_mask / 255.0
            ground_truths.append(normalized_gt)
            # Cache it for next time
            np.save(os.path.join(gt_cache_dir,
                    f"{os.path.splitext(image_name)[0]}.npy"), normalized_gt)

    # Load or Generate Raw Predictions ---
    raw_predictions = []

    for image_name in tqdm(image_files, desc="Generating Raw Predictions"):
        image_path = os.path.join(image_dir, image_name)
        raw_pred = predict_raw_mask(
            model, image_path, config['train_size'], device, save_logits_path=os.path.join(pred_cache_dir,  f"{os.path.splitext(image_name)[0]}.pt"))
        raw_predictions.append(raw_pred)

    # Step 2: Test thresholds on the pre-computed raw predictions
    threshold_config = config.get('threshold_optimization', {})
    start = threshold_config.get('start', 0.5)
    end = threshold_config.get('end', 1.0)
    num_steps = threshold_config.get('num_steps', 20)

    thresholds = np.linspace(start, end, num_steps)
    iou_scores = []

    for th in tqdm(thresholds, desc="Testing Thresholds"):
        avg_iou = 0
        for raw_pred, gt_mask in zip(raw_predictions, ground_truths):
            # Fmeasure_calu returns (Prec, Rec, Spec, Dice, F-measure, IoU)
            *_, iou = Fmeasure_calu(raw_pred, gt_mask, th)
            avg_iou += iou
        avg_iou /= len(raw_predictions)
        iou_scores.append(avg_iou)

    best_iou = max(iou_scores)
    best_threshold = thresholds[np.argmax(iou_scores)]

    # --- Post-Hoc Analysis with Best Threshold ---
    print(
        f"\nStarting post-hoc analysis with best threshold: {best_threshold:.4f}")
    all_ious = []
    os.makedirs(save_low_iou_dir, exist_ok=True)

    for i, (raw_pred, gt_mask) in enumerate(tqdm(zip(raw_predictions, ground_truths), total=len(raw_predictions), desc="Analyzing with Best Threshold")):
        *_, iou = Fmeasure_calu(raw_pred, gt_mask, best_threshold)
        all_ious.append(iou)

        if iou < config.get('low_iou_threshold', 0.8):
            image_name = image_files[i]
            image_path = os.path.join(image_dir, image_name)

            try:
                original_image = cv2.imread(image_path)
                if original_image is None:
                    print(f"Warning: Could not read image at {image_path}")
                    continue

                # Resize to match the prediction size for visualization
                pred_height, pred_width = raw_pred.shape
                original_image = cv2.resize(
                    original_image, (pred_width, pred_height))

                # Binarize prediction and ground truth for display
                pred_mask = (raw_pred >= best_threshold).astype(np.uint8) * 255
                gt_mask_display = (gt_mask > 0.5).astype(np.uint8) * 255

                # Convert single-channel masks to 3-channel BGR for concatenation
                pred_mask_bgr = cv2.cvtColor(pred_mask, cv2.COLOR_GRAY2BGR)
                gt_mask_bgr = cv2.cvtColor(gt_mask_display, cv2.COLOR_GRAY2BGR)

                height, width, channels = original_image.shape
                separator_width = 10
                white_separator = np.full(
                    (height, separator_width, 3), 255, dtype=np.uint8)

                # Create a side-by-side comparison: Original | Ground Truth | Prediction
                comparison_img = np.concatenate(
                    [original_image, white_separator, gt_mask_bgr, white_separator, pred_mask_bgr], axis=1)

                cv2.putText(comparison_img, f"IoU: {iou:.4f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

                save_path = os.path.join(
                    save_low_iou_dir, f"{os.path.splitext(image_name)[0]}_iou_{iou:.4f}.png")
                cv2.imwrite(save_path, comparison_img)

            except Exception as e:
                print(f"Error saving low IoU image for {image_name}: {e}")

    # --- Plot IoU Distribution Histogram ---
    plt.figure(figsize=(12, 7))
    plt.hist(all_ious, bins=30, color='c', edgecolor='k', alpha=0.7)
    plt.title(
        f'Distribution of IoU Scores (Best Threshold: {best_threshold:.4f})', fontsize=16)
    plt.xlabel('Intersection over Union (IoU)', fontsize=12)
    plt.ylabel('Number of Images', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.axvline(np.mean(all_ious), color='r', linestyle='dashed',
                linewidth=2, label=f'Mean IoU: {np.mean(all_ious):.4f}')
    plt.legend()

    hist_filename = os.path.join(
        config['output_dir'], f"iou_distribution_{config['run_timestamp']}.png")
    plt.savefig(hist_filename)
    print(f"IoU distribution histogram saved to {hist_filename}")
    print(
        f"\nBest Threshold: {best_threshold:.4f} -> Best IoU: {best_iou:.4f}")

    # Step 3: Plot the results
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, iou_scores, marker='o', linestyle='--')
    plt.title('IoU vs. Binarization Threshold')
    plt.xlabel('Threshold')
    plt.ylabel('Mean IoU on Validation Set')
    plt.grid(True)
    plt.axvline(x=best_threshold, color='r', linestyle='--',
                label=f'Best Threshold: {best_threshold:.4f}')
    plt.legend()
    plot_filename = os.path.join(
        config['output_dir'], f"threshold_optimization_{config['run_timestamp']}.png")
    plt.savefig(plot_filename)
    print(f"Threshold plot saved to {plot_filename}")

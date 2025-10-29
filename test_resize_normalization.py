import cv2
import numpy as np
import albumentations as A
import os
from tqdm import tqdm


def get_image_names(name_file_path):
    """Reads a list of image names from a text file."""
    with open(name_file_path, 'r') as f:
        return [line.strip() for line in f if line.strip()]


def calculate_iou(mask1, mask2):
    """Calculates Intersection over Union (IoU) for two binary masks."""
    mask1 = mask1 > 127  # Binarize
    mask2 = mask2 > 127  # Binarize

    intersection = np.logical_and(mask1, mask2)
    union = np.logical_or(mask1, mask2)

    if np.sum(union) == 0:
        return 1.0  # If both masks are empty, they are perfectly overlapping

    iou_score = np.sum(intersection) / np.sum(union)
    return iou_score


def main():
    # --- Configuration ---
    train_size = 352
    raw_data_dir = "/home/hoang/python/polyp_segmentation/data/raw"
    name_file_path = os.path.join(raw_data_dir, 'name.txt')

    image_ids = get_image_names(name_file_path)
    num_images = len(image_ids)

    interpolation_methods = {
        "INTER_NEAREST": cv2.INTER_NEAREST,
        "INTER_LINEAR": cv2.INTER_LINEAR,
        "INTER_AREA": cv2.INTER_AREA,
        "INTER_CUBIC": cv2.INTER_CUBIC,
        "INTER_LANCZOS4": cv2.INTER_LANCZOS4,
    }

    results = {}

    for name, method in interpolation_methods.items():
        print(f"\n--- Testing Interpolation Method: {name} ---")
        total_iou = 0.0

        transform = A.Compose([
            A.LongestMaxSize(max_size=train_size, interpolation=method),
            A.PadIfNeeded(min_height=train_size, min_width=train_size,
                          border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
        ])

        # Use a temporary variable for image count in case of skips
        current_run_img_count = num_images
        for img_id in tqdm(image_ids, desc=f"Testing {name}"):
            mask_path = os.path.join(raw_data_dir, 'masks', img_id)

            original_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if original_mask is None:
                print(f"Warning: Could not load mask {img_id}, skipping.")
                current_run_img_count -= 1
                continue
            original_h, original_w = original_mask.shape

            # --- Downscale ---
            transformed = transform(image=np.zeros(
                (original_h, original_w, 3), dtype=np.uint8), mask=original_mask)
            downscaled_mask = (
                transformed['mask'] > 127).astype(np.uint8) * 255

            # --- FIX: Crop the padding before resizing ---
            if original_h > original_w:
                h_after_resize = train_size
                w_after_resize = int(original_w * (train_size / original_h))
            else:
                w_after_resize = train_size
                h_after_resize = int(original_h * (train_size / original_w))

            pad_top = (train_size - h_after_resize) // 2
            pad_left = (train_size - w_after_resize) // 2

            cropped_downscaled_mask = downscaled_mask[
                pad_top:pad_top + h_after_resize,
                pad_left:pad_left + w_after_resize
            ]

            # --- Upscale ---
            restored_mask = cv2.resize(
                cropped_downscaled_mask, (original_w, original_h), interpolation=method)

            # --- Calculate IoU ---
            total_iou += calculate_iou(original_mask, restored_mask)

        avg_iou = total_iou / current_run_img_count
        results[name] = avg_iou

    # --- Sort and Print Results ---
    sorted_results = sorted(
        results.items(), key=lambda item: item[1], reverse=True)

    print("\n-------------------- Resize Method Comparison --------------------")
    print("| Interpolation Method | Average IoU (data loss from resize) |")
    print("|----------------------|-------------------------------------|")
    for name, avg_iou in sorted_results:
        print(f"| {name:<20} | {avg_iou:<35.8f} |")
    print("------------------------------------------------------------------")

    best_method, best_iou = sorted_results[0]
    print(
        f"\nConclusion: '{best_method}' is the best classical interpolation method, preserving an IoU of {best_iou:.4f}.")


if __name__ == "__main__":
    main()

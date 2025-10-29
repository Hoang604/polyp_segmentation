import cv2
import os
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

def get_image_names(name_file_path):
    """Reads a list of image names from a text file."""
    with open(name_file_path, 'r') as f:
        return [line.strip() for line in f if line.strip()]

def analyze_dimensions():
    # --- Configuration ---
    raw_data_dir = "/home/hoang/python/polyp_segmentation/data/raw"
    name_file_path = os.path.join(raw_data_dir, 'name.txt')
    output_plot_path = "dataset_dimensions_analysis.png"

    image_ids = get_image_names(name_file_path)
    dimensions = []

    print(f"Analyzing dimensions of {len(image_ids)} images...")
    for img_id in tqdm(image_ids, desc="Analyzing Images"):
        img_path = os.path.join(raw_data_dir, 'images', img_id)
        try:
            # Read image shape without loading the full image into memory
            img = cv2.imread(img_path)
            if img is not None:
                h, w, _ = img.shape
                dimensions.append((w, h))
            else:
                print(f"Warning: Could not read image {img_id}")
        except Exception as e:
            print(f"Error processing {img_id}: {e}")

    if not dimensions:
        print("No image dimensions were collected. Exiting.")
        return

    # --- Statistical Analysis ---
    dims_array = np.array(dimensions)
    widths = dims_array[:, 0]
    heights = dims_array[:, 1]

    print("\n-------------------- Dimension Statistics --------------------")
    print(f"Width  -> Min: {np.min(widths):>5}, Max: {np.max(widths):>5}, Mean: {np.mean(widths):>7.2f}, Median: {np.median(widths):>5.0f}")
    print(f"Height -> Min: {np.min(heights):>5}, Max: {np.max(heights):>5}, Mean: {np.mean(heights):>7.2f}, Median: {np.median(heights):>5.0f}")
    print("------------------------------------------------------------")

    # --- Visualization ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Scatter plot of all dimensions
    ax.scatter(widths, heights, alpha=0.5, edgecolors='k', s=50, label=f'{len(dimensions)} images')
    
    # Mark the median and mean points
    ax.scatter(np.median(widths), np.median(heights), color='red', s=200, marker='X', label=f'Median (w={np.median(widths):.0f}, h={np.median(heights):.0f})')
    ax.scatter(np.mean(widths), np.mean(heights), color='orange', s=200, marker='P', label=f'Mean (w={np.mean(widths):.0f}, h={np.mean(heights):.0f})')

    # Add lines for our SR-CNN output sizes
    ax.axhline(y=704, color='green', linestyle='--', label='SR-CNN 2x (704px)')
    ax.axvline(x=704, color='green', linestyle='--')
    ax.axhline(y=1056, color='purple', linestyle='--', label='SR-CNN 3x (1056px)')
    ax.axvline(x=1056, color='purple', linestyle='--')

    ax.set_title('Distribution of Image Dimensions in the Dataset', fontsize=16)
    ax.set_xlabel('Width (pixels)', fontsize=12)
    ax.set_ylabel('Height (pixels)', fontsize=12)
    ax.legend()
    ax.grid(True)
    ax.set_aspect('equal', adjustable='box')

    plt.savefig(output_plot_path)
    print(f"\nAnalysis plot saved to: {output_plot_path}")

if __name__ == "__main__":
    analyze_dimensions()

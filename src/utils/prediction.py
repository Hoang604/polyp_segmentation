import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os


def construct_final_ouput(model_outputs):
    res2, res3, res4, res5, res2_bg, res3_bg, res4_bg, res5_bg = model_outputs

    res = res2 + res3 + res4 + res5
    return res


def remove_small_polyps(mask, min_size=700):
    # Find contours in the binary mask
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        # Calculate the area of the contour
        area = cv2.contourArea(contour)

        # If the area is smaller than the minimum size, fill it with black
        if area < min_size:
            cv2.drawContours(mask, [contour], -1, (0), -1)

    return mask


def predict_image(model, image_path, train_size, device, return_steps=False, threshold=0.9):
    """
    Runs inference on a single image, with an option to return intermediate steps.

    Args:
        model (torch.nn.Module): The trained segmentation model.
        image_path (str): Path to the input image.
        train_size (int): The size the model was trained on (used for resizing).
        device (torch.device): The device to run inference on.
        return_steps (bool): If True, returns a dict of intermediate images.
        threshold (float): The threshold for binarizing the mask (0-1).

    Returns:
        np.ndarray or dict: The final binary segmentation mask or a dictionary of steps.
    """
    # Read and get original dimensions
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_h, original_w, _ = image.shape

    # Define normalization parameters
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # Pre-inference transformation
    transform = A.Compose([
        A.LongestMaxSize(max_size=train_size,
                         interpolation=cv2.INTER_LINEAR),
        A.PadIfNeeded(min_height=train_size, min_width=train_size,
                      border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

    model.eval()
    with torch.no_grad():
        # Process image for model input
        processed_tensor = transform(image=image)['image']
        input_tensor = processed_tensor.unsqueeze(0).to(device)

        # Get prediction
        outputs = model(input_tensor)

        # Handle different model output structures (especially for PraNet)
        if isinstance(outputs, (list, tuple)):
            final_output = construct_final_ouput(outputs)
            raw_prediction = torch.sigmoid(
                final_output).squeeze().cpu().numpy()
        else:
            raw_prediction = torch.sigmoid(outputs).squeeze().cpu().numpy()

    # --- Post-processing ---
    # Determine resized dimensions to calculate padding
    if original_h > original_w:
        h_after_resize = train_size
        w_after_resize = int(original_w * (train_size / original_h))
    else:
        w_after_resize = train_size
        h_after_resize = int(original_h * (train_size / original_w))

    # Crop the prediction to remove padding
    pad_top = (train_size - h_after_resize) // 2
    pad_left = (train_size - w_after_resize) // 2
    cropped_mask = raw_prediction[pad_top:pad_top +
                                  h_after_resize, pad_left:pad_left + w_after_resize]

    # Resize the cropped mask back to original image size
    full_sized_mask = cv2.resize(
        cropped_mask, (original_w, original_h), interpolation=cv2.INTER_LINEAR)

    # Binarize the final output using the threshold parameter
    binary_mask = (full_sized_mask >= threshold).astype(np.uint8) * 255

    binary_mask = remove_small_polyps(binary_mask)

    # --- Return requested output ---
    if return_steps:
        # Create a viewable version of the transformed image
        transformed_for_viz = processed_tensor.permute(1, 2, 0).cpu().numpy()
        transformed_for_viz = (transformed_for_viz *
                               np.array(std)) + np.array(mean)
        transformed_for_viz = np.clip(transformed_for_viz, 0, 1)

        steps = {
            "original": image,
            "transformed": transformed_for_viz,
            "raw_output": raw_prediction,
            "final_mask": binary_mask
        }
        return steps
    else:
        return binary_mask


def predict_raw_mask(model, image_path, train_size, device, save_logits_path, use_cache=False):
    """
    Runs inference and returns the raw, full-sized probability mask.

    Args:
        model (torch.nn.Module): The trained segmentation model.
        image_path (str): Path to the input image.
        train_size (int): The size the model was trained on (used for resizing).
        device (torch.device): The device to run inference on.

    Returns:
        np.ndarray: The raw probability mask, resized to original dimensions.
    """
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_h, original_w, _ = image.shape
    if use_cache and os.path.exists(save_logits_path):
        outputs = torch.load(save_logits_path, weights_only=True)
    else:
        transform = A.Compose([
            A.LongestMaxSize(max_size=train_size,
                             interpolation=cv2.INTER_LINEAR),
            A.PadIfNeeded(min_height=train_size, min_width=train_size,
                          border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

        model.eval()
        with torch.no_grad():
            processed_tensor = transform(image=image)['image']
            input_tensor = processed_tensor.unsqueeze(0).to(device)
            outputs = model(input_tensor)
            if use_cache:
                torch.save(outputs, save_logits_path)

    if isinstance(outputs, (list, tuple)):
        # --- Plotting intermediate tensors ---
        # import matplotlib.pyplot as plt
        # for i, tensor in enumerate(outputs):
        #     plt.figure(figsize=(10, 5))
        #     plt.subplot(1, 2, 1)
        #     plt.imshow(tensor.squeeze().cpu().numpy(), cmap='gray')
        #     plt.title(f'Tensor {i}')
        #     plt.subplot(1, 2, 2)
        #     plt.imshow(torch.sigmoid(tensor).squeeze().cpu().numpy(), cmap='gray')
        #     plt.title(f'Tensor {i} (Sigmoid)')
        #     plt.show()
        # ------------------------------------

        final_output = construct_final_ouput(outputs)
        raw_prediction = torch.sigmoid(
            final_output).squeeze().cpu().numpy()
    else:
        raw_prediction = torch.sigmoid(outputs).squeeze().cpu().numpy()

    if original_h > original_w:
        h_after_resize = train_size
        w_after_resize = int(original_w * (train_size / original_h))
    else:
        w_after_resize = train_size
        h_after_resize = int(original_h * (train_size / original_w))

    pad_top = (train_size - h_after_resize) // 2
    pad_left = (train_size - w_after_resize) // 2
    cropped_mask = raw_prediction[pad_top:pad_top +
                                  h_after_resize, pad_left:pad_left + w_after_resize]

    full_sized_mask = cv2.resize(
        cropped_mask, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
    return full_sized_mask


def predict_mask(model, image_path, device, threshold=0.5):
    """
    Runs inference on a single image using a 'divisible by 32' resizing strategy.

    Args:
        model (torch.nn.Module): The trained segmentation model.
        image_path (str): Path to the input image.
        device (torch.device): The device to run inference on.
        threshold (float): The threshold for binarizing the mask (0-1).

    Returns:
        np.ndarray: The final binary segmentation mask.
    """
    # Read and get original dimensions
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_h, original_w, _ = image.shape

    # Calculate the target size
    target_h = (original_h + 31) // 32 * 32
    target_w = (original_w + 31) // 32 * 32

    # Define normalization parameters
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # Pre-inference transformation
    transform = A.Compose([
        A.PadIfNeeded(min_height=target_h, min_width=target_w,
                      border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

    model.eval()
    with torch.no_grad():
        # Process image for model input
        processed_tensor = transform(image=image)['image']
        input_tensor = processed_tensor.unsqueeze(0).to(device)

        # Get prediction
        outputs = model(input_tensor)

        # Handle different model output structures
        if isinstance(outputs, (list, tuple)):
            final_output = construct_final_ouput(outputs)
            raw_prediction = torch.sigmoid(
                final_output).squeeze().cpu().numpy()
        else:
            raw_prediction = torch.sigmoid(outputs).squeeze().cpu().numpy()

    # --- Post-processing ---
    # Crop the prediction to remove padding
    pad_top = (target_h - original_h) // 2
    pad_left = (target_w - original_w) // 2
    cropped_mask = raw_prediction[pad_top:pad_top +
                                  original_h, pad_left:pad_left + original_w]

    # Resize the mask back to original image size
    full_sized_mask = cv2.resize(
        cropped_mask, (original_w, original_h), interpolation=cv2.INTER_LINEAR)

    # Binarize the final output
    binary_mask = (full_sized_mask >= threshold).astype(np.uint8) * 255

    return binary_mask

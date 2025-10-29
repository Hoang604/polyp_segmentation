"""
Lovasz-Softmax and Jaccard hinge loss in PyTorch
Maxim Berman 2018 ESAT-PSI KU Leuven (MIT License)
"""

import torch
import torch.nn.functional as F

# --------------------------- PRANET LOSSES ---------------------------


def IoU(pred, mask, eps=1e-6):
    """
    Computes the Intersection over Union (IoU) between the predicted and ground truth masks.

    Args:
        pred (torch.Tensor): The predicted mask tensor with values between 0 and 1.
        mask (torch.Tensor): The ground truth mask tensor with values between 0 and 1.
        eps (float): A small value to avoid division by zero.
    Returns:
        float: The IoU score.
    """
    intersection = (pred * mask).sum(dim=(2, 3))
    union = (pred + mask).sum(dim=(2, 3)) - intersection
    iou = (intersection + eps) / (union + eps)
    return iou.mean()


def IoU_np(pred, mask, eps=1e-6):
    """
    Computes the Intersection over Union (IoU) between the predicted and ground truth masks.

    Args:
        pred (np.ndarray): The predicted mask array with values between 0 and 1, shape (h, w).
        mask (np.ndarray): The ground truth mask array with values between 0 and 1, shape (h, w).
        eps (float): A small value to avoid division by zero.
    Returns:
        float: The IoU score.
    """
    intersection = (pred * mask).sum()
    union = (pred + mask).sum() - intersection
    iou = (intersection + eps) / (union + eps)
    return iou


def structure_loss(pred, pred_bg, mask_fg, mask_bg):
    """
    The structure loss from PraNet.
    """
    weit = 1 + 5*torch.abs(F.avg_pool2d(mask_fg,
                           kernel_size=31, stride=1, padding=15) - mask_fg)

    wbce = F.binary_cross_entropy_with_logits(pred, mask_fg, reduction='none')
    wbce = (weit*wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    wbce2 = F.binary_cross_entropy_with_logits(
        pred_bg, mask_bg, reduction='none')
    wbce2 = (weit*wbce2).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask_fg)*weit).sum(dim=(2, 3))
    union = ((pred + mask_fg)*weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1)/(union - inter+1)

    # return (0.1*wbce + 0.8 * wiou + 0.1*wbce2).mean()
    return wiou.mean()
    # return


def standard_iou_loss(pred, pred_bg, mask_fg, mask_bg):
    """
    A standard Intersection over Union loss.
    This directly optimizes the competition metric.
    The signature is matched with structure_loss for compatibility,
    but pred_bg and mask_bg are unused.
    """
    # Apply sigmoid to get probabilities for the foreground prediction
    pred = torch.sigmoid(pred)

    # Calculate intersection using the foreground mask
    inter = (pred * mask_fg).sum(dim=(2, 3))

    # Calculate union using the foreground mask
    union = (pred + mask_fg).sum(dim=(2, 3)) - inter

    # Calculate IoU score and then the loss
    # Add 1 for numerical stability (epsilon)
    # The variable name is changed to avoid confusion with the original wiou
    iou_loss = 1 - (inter + 1) / (union + 1)

    return iou_loss.mean()


def standard_iou_loss_both(pred, pred_bg, mask_fg, mask_bg):
    pred = torch.sigmoid(pred)
    pred_bg = torch.sigmoid(pred_bg)

    # Calculate intersection using the foreground mask
    inter = (pred * mask_fg).sum(dim=(2, 3))
    bg_inter = (pred_bg * mask_bg).sum(dim=(2, 3))

    # Calculate union using the foreground mask
    union = (pred + mask_fg).sum(dim=(2, 3)) - inter
    bg_union = (pred_bg + mask_bg).sum(dim=(2, 3)) - bg_inter

    # Calculate IoU score and then the loss
    # Add 1 for numerical stability (epsilon)
    # The variable name is changed to avoid confusion with the original wiou
    iou_loss = 1 - (inter + 1) / (union + 1)
    bg_iou_loss = 1 - (bg_inter) / (bg_union + 1)

    return (iou_loss + bg_iou_loss).mean()


def pranet_total_loss(preds, masks, loss_to_use=None):
    """
    Calculates the total loss for the PraNet model.
    MODIFIED: Now returns a dictionary containing the total loss and all partial losses.
    """
    # Unpack predictions
    lateral_map_2_fg, lateral_map_3_fg, lateral_map_4_fg, lateral_map_5_fg, \
        lateral_map_2_bg, lateral_map_3_bg, lateral_map_4_bg, lateral_map_5_bg = preds

    # Create background mask
    masks_bg = 1 - masks
    if loss_to_use == 'standard_iou':
        loss_function = standard_iou_loss
    else:
        loss_function = structure_loss

    # Calculate loss for each scale
    loss5 = loss_function(lateral_map_2_fg, lateral_map_2_bg, masks, masks_bg)
    loss4 = loss_function(lateral_map_3_fg, lateral_map_3_bg, masks, masks_bg)
    loss3 = loss_function(lateral_map_4_fg, lateral_map_4_bg, masks, masks_bg)
    loss2 = loss_function(lateral_map_5_fg, lateral_map_5_bg, masks, masks_bg)

    # Sum the losses
    total = loss2 + loss3 + loss4 + loss5

    # Combine the losses.
    losses = {
        'total': total,
        'loss2': loss2,
        'loss3': loss3,
        'loss4': loss4,
        'loss5': loss5
    }
    return losses

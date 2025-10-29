from src.utils.eval_functions import StructureMeasure, original_WFb, EnhancedMeasure, Fmeasure_calu
from src.utils.utils import clip_gradient
from src.losses.loss import pranet_total_loss
from data.dataset import PolypDataset
from albumentations.pytorch import ToTensorV2
import albumentations as A
import torch.nn.functional as F
import cv2
import numpy as np
import os
from tqdm import tqdm
import segmentation_models_pytorch as smp
from torchvision.utils import make_grid
from torch.utils.tensorboard import SummaryWriter
import torch


def setup_training(config, device):
    """Initializes model, optimizer, and scheduler."""
    model_name = config.get('model_name')
    if model_name == 'PraNet_V2':
        from src.models.pranet import PraNet_V2
        model = PraNet_V2(num_class=1).to(device)
    elif model_name == 'PVT_PraNet_V2':
        from src.models.pranet import PVT_PraNet_V2
        model = PVT_PraNet_V2(num_class=1).to(device)
    else:
        raise ValueError(f"Model '{model_name}' not supported.")
    print(f"Using model: {model_name}")

    if config['optimizer'] == 'AdamW':
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(config.get('learning_rate', 1e-5)), weight_decay=1e-3)
    elif config['optimizer'] == 'SGD':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(config.get('learning_rate', 1e-3)),
            momentum=float(config.get('momentum', 0.9)),
            weight_decay=float(config.get('weight_decay', 1e-4))
        )
    else:
        raise ValueError(f"Optimizer {config['optimizer']} not supported.")

    if config['scheduler'] == 'cosine_annealing':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(config.get('epochs', 50)), eta_min=float(config.get('eta_min', 1e-6)))
    else:
        raise ValueError(f"Scheduler {config['scheduler']} not supported.")

    return model, optimizer, scheduler


def resume_from_checkpoint(config, model, optimizer, scheduler, device, fold_num=None):
    """Resumes training from a checkpoint if available."""
    start_epoch, global_step, best_iou, best_loss = 0, 0, 0.0, float('inf')
    resume_timestamp = config.get('resume_run_timestamp')
    if resume_timestamp:
        resume_checkpoint_dir = os.path.join(
            'outputs', 'checkpoints', str(resume_timestamp))

        chkpt_filename = f'latest_checkpoint_fold_{fold_num}.pth' if fold_num is not None else 'latest_checkpoint.pth'
        checkpoint_path = os.path.join(resume_checkpoint_dir, chkpt_filename)

        if os.path.exists(checkpoint_path):
            print(f"Resuming training from checkpoint: {checkpoint_path}")
            checkpoint = torch.load(
                checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            global_step = checkpoint.get('global_step', 0)
            best_iou = checkpoint.get('best_iou', 0.0)
            best_loss = checkpoint.get('best_loss', float('inf'))

            resume_msg = f"Resumed from Epoch {start_epoch}."
            # The primary metric for saving the best model is IoU in all training modes.
            if fold_num is not None:
                resume_msg += f" Best IoU for Fold {fold_num} was {best_iou:.4f}."
            else:
                resume_msg += f" Best IoU was {best_iou:.4f}."
            print(resume_msg)
        else:
            print(
                f"Warning: Checkpoint path not found, starting from scratch: {checkpoint_path}")

    return start_epoch, global_step, best_iou, best_loss


def train_one_epoch(model, train_loader, optimizer, scheduler, config, device, writer, epoch, global_step):
    """Runs a single training epoch."""
    model.train()
    epoch_train_loss = 0.0
    size_rates = [1]
    model_name = config.get('model_name')

    with tqdm(train_loader, desc=f"Epoch {epoch+1}/{int(config.get('epochs', 50))} [Train]") as train_pbar:
        for images, masks in train_pbar:
            images, masks = images.to(device), masks.to(device)

            # NOTE: Logic bên trong vòng lặp 'rate' không cộng dồn loss,
            # mỗi lần lặp là một bước tối ưu hóa riêng biệt.
            # Loss được hiển thị và ghi lại là của lần lặp cuối cùng (rate=1.25).
            for rate in size_rates:
                optimizer.zero_grad()

                train_size = int(round(config['train_size'] * rate / 32) * 32)
                scaled_images = F.interpolate(images, size=(
                    train_size, train_size), mode='bilinear', align_corners=False)
                scaled_masks = F.interpolate(masks, size=(
                    train_size, train_size), mode='bilinear', align_corners=False)

                outputs = model(scaled_images)

                loss_info = pranet_total_loss(
                    outputs, scaled_masks, loss_to_use=config['loss_to_use'])
                loss = loss_info['total']

                loss.backward()
                if config.get('gradient_clip'):
                    clip_gradient(optimizer, config['gradient_clip'])
                optimizer.step()

            # --- PHẦN LOGGING ĐÃ ĐƯỢC THAY ĐỔI ---
            # Hiển thị loss tổng trên thanh tqdm
            train_pbar.set_postfix(loss=f'{loss.item():.4f}')

            # Ghi log các loss con và loss tổng lên TensorBoard
            for loss_name, loss_value in loss_info.items():
                if loss_name in ['total', 'loss2']:
                    writer.add_scalar(
                        f'Loss/train_{loss_name}', loss_value.item(), global_step)

            global_step += 1
            epoch_train_loss += loss.item()  # Cộng dồn loss tổng cho trung bình epoch

    avg_epoch_loss = epoch_train_loss / len(train_loader)
    writer.add_scalar('Loss/train_epoch', avg_epoch_loss, epoch)
    writer.add_scalar('LR', scheduler.get_last_lr()[0], epoch)

    return avg_epoch_loss, global_step


def log_prediction_examples(model, image_ids, data_dir, config, device, writer, epoch, tag_prefix='Validation'):
    """Logs prediction examples to TensorBoard."""
    model.eval()
    iou_threshold = config.get('iou_threshold', 0.5)

    pred_transform = A.Compose([
        A.LongestMaxSize(max_size=config['train_size']),
        A.PadIfNeeded(min_height=config['train_size'], min_width=config['train_size'],
                      border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    for img_id in image_ids:
        img_path = os.path.join(data_dir, 'images', img_id)
        mask_path = os.path.join(data_dir, 'masks', img_id)

        original_image = cv2.imread(img_path)
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        original_h, original_w, _ = original_image.shape

        processed_image = pred_transform(image=original_image)[
            'image'].unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(processed_image)

        final_output = outputs[0] + outputs[1] + outputs[2] + outputs[3]
        pred_mask_raw = torch.sigmoid(final_output).squeeze().cpu().numpy()

        # Determine resized dimensions to calculate padding
        if original_h > original_w:
            h_after_resize = config['train_size']
            w_after_resize = int(
                original_w * (config['train_size'] / original_h))
        else:
            w_after_resize = config['train_size']
            h_after_resize = int(
                original_h * (config['train_size'] / original_w))

        # Crop the prediction to remove padding
        pad_top = (config['train_size'] - h_after_resize) // 2
        pad_left = (config['train_size'] - w_after_resize) // 2
        cropped_mask = pred_mask_raw[pad_top:pad_top +
                                     h_after_resize, pad_left:pad_left + w_after_resize]

        # Resize the cropped mask back to original image size and binarize
        pred_mask_np = (cv2.resize(cropped_mask, (original_w, original_h),
                        interpolation=cv2.INTER_LINEAR) >= iou_threshold).astype(np.uint8) * 255
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        log_size = (256, 256)
        original_image_log = cv2.resize(
            original_image, log_size, interpolation=cv2.INTER_LINEAR)
        gt_mask_log = cv2.resize(
            gt_mask, log_size, interpolation=cv2.INTER_LINEAR)
        pred_mask_np_log = cv2.resize(
            pred_mask_np, log_size, interpolation=cv2.INTER_LINEAR)

        img_tensor = torch.from_numpy(
            original_image_log).permute(2, 0, 1) / 255.0
        gt_tensor = torch.from_numpy(gt_mask_log).unsqueeze(
            0).repeat(3, 1, 1) / 255.0
        pred_tensor = torch.from_numpy(
            pred_mask_np_log).unsqueeze(0).repeat(3, 1, 1) / 255.0

        grid = make_grid([img_tensor, gt_tensor, pred_tensor], nrow=3)
        writer.add_image(f'{tag_prefix}-Images/{img_id}', grid, epoch)


def validate_and_evaluate(model, val_loader, val_dataset, config, device, writer, epoch, log_image_ids):
    """
    Runs validation, computes detailed metrics for each PraNet output, and logs all results.
    This is a complete, runnable version with correct post-processing.
    """
    model.eval()
    model_name = config.get('model_name')
    iou_threshold = config.get('iou_threshold', 0.5)
    train_size = config['train_size']

    # --- 1. Khởi tạo các Dictionary để lưu trữ Metrics ---
    val_losses = {'total': 0.0, 'loss2': 0.0}
    output_keys = ['map5', 'total']

    val_ious_fixed = {key: 0.0 for key in output_keys}
    val_ious_resized = {key: 0.0 for key in output_keys}
    adv_metrics = {'S_measure': 0.0, 'E_measure': 0.0,
                   'wF_measure': 0.0, 'MAE': 0.0}

    with torch.no_grad():
        # --- 2. Vòng lặp 1: Tính toán trên Batch (Loss & IoU kích thước cố định) ---
        for images, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{int(config.get('epochs', 50))} [Val Fixed]"):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)

            loss_info = pranet_total_loss(
                outputs, masks, loss_to_use=config['loss_to_use'])
            for name, value in loss_info.items():
                if name in val_losses:
                    val_losses[name] += value.item()

            lateral_map_2, lateral_map_3, lateral_map_4, lateral_map_5 = outputs[:4]
            preds_for_iou = {
                'map5': torch.sigmoid(lateral_map_5),
                'total': torch.sigmoid(lateral_map_2 + lateral_map_3 + lateral_map_4 + lateral_map_5)
            }

            # Tính IoU kích thước cố định cho tất cả các đầu ra
            for name, pred in preds_for_iou.items():
                batch_iou = 0
                for i in range(pred.shape[0]):
                    pred_np = pred[i].squeeze().cpu().numpy()
                    mask_np = masks[i].squeeze().cpu().numpy()
                    *_, iou = Fmeasure_calu(pred_np, mask_np, iou_threshold)
                    batch_iou += iou
                val_ious_fixed[name] += batch_iou / pred.shape[0]

            # Tính các Metrics nâng cao (chỉ trên đầu ra 'total')
            pred_total_batch = preds_for_iou['total']
            for i in range(images.size(0)):
                pred_np = pred_total_batch[i].squeeze().cpu().numpy()
                mask_np = masks[i].squeeze().cpu().numpy()
                adv_metrics['S_measure'] += StructureMeasure(pred_np, mask_np)
                adv_metrics['E_measure'] += EnhancedMeasure(pred_np, mask_np)
                adv_metrics['wF_measure'] += original_WFb(pred_np, mask_np)
                adv_metrics['MAE'] += np.mean(np.abs(pred_np - mask_np))

        # --- 3. Vòng lặp 2: Tính toán trên từng ảnh (IoU kích thước gốc - Chính xác) ---
        pred_transform = A.Compose([
            A.LongestMaxSize(max_size=train_size),
            A.PadIfNeeded(min_height=train_size, min_width=train_size,
                          border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

        for image_id in tqdm(val_dataset.image_ids, desc=f"Epoch {epoch+1}/{int(config.get('epochs', 50))} [Val Resized]"):
            image_path = os.path.join(
                config['validation_data_dir'], 'images', image_id)
            mask_path = os.path.join(
                config['validation_data_dir'], 'masks', image_id)

            original_image = cv2.imread(image_path)
            original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
            original_h, original_w, _ = original_image.shape

            processed_image = pred_transform(image=original_image)[
                'image'].unsqueeze(0).to(device)
            outputs = model(processed_image)

            lateral_map_2, lateral_map_3, lateral_map_4, lateral_map_5 = outputs[:4]
            preds_raw = {
                'map5': torch.sigmoid(lateral_map_5),
                'total': torch.sigmoid(lateral_map_2 + lateral_map_3 + lateral_map_4 + lateral_map_5)
            }

            # Logic đảo ngược padding, giống hệt predict_raw_mask
            if original_h > original_w:
                h_after_resize = train_size
                w_after_resize = int(original_w * (train_size / original_h))
            else:
                w_after_resize = train_size
                h_after_resize = int(original_h * (train_size / original_w))
            pad_top = (train_size - h_after_resize) // 2
            pad_left = (train_size - w_after_resize) // 2

            original_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) / 255.0

            for name, pred_tensor in preds_raw.items():
                pred_np_raw = pred_tensor.squeeze().cpu().numpy()
                cropped_mask = pred_np_raw[pad_top:pad_top +
                                           h_after_resize, pad_left:pad_left + w_after_resize]
                pred_resized = cv2.resize(
                    cropped_mask, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
                *_, iou = Fmeasure_calu(pred_resized,
                                        original_mask, iou_threshold)
                val_ious_resized[name] += iou

    # --- 4. Tính trung bình và Ghi log lên TensorBoard ---
    num_batches = len(val_loader)
    num_images = len(val_dataset)

    # Ghi log Losses
    for name, value in val_losses.items():
        avg_loss = value / num_batches
        writer.add_scalar(f'Loss/val_{name}', avg_loss, epoch)
        val_losses[name] = avg_loss

    # Ghi log IoU kích thước cố định
    for name, value in val_ious_fixed.items():
        avg_iou_fixed = value / num_batches
        writer.add_scalar(f'IoU/val_fixed_{name}', avg_iou_fixed, epoch)
        val_ious_fixed[name] = avg_iou_fixed

    # Ghi log IoU kích thước gốc
    for name, value in val_ious_resized.items():
        avg_iou_resized = value / num_images
        writer.add_scalar(f'IoU/val_resized_{name}', avg_iou_resized, epoch)
        val_ious_resized[name] = avg_iou_resized

    # Ghi log các Metrics nâng cao
    for name, value in adv_metrics.items():
        avg_metric = value / num_images
        writer.add_scalar(f'Advanced/{name}', avg_metric, epoch)
        adv_metrics[name] = avg_metric

    # Ghi log ảnh ví dụ
    log_prediction_examples(
        model, log_image_ids, config['raw_data_dir'], config, device, writer, epoch, tag_prefix='Validation')

    # Trả về các metrics chính để theo dõi
    return val_losses['total'], val_ious_fixed['total'], val_ious_resized['total'], \
        adv_metrics['S_measure'], adv_metrics['E_measure'], adv_metrics['wF_measure'], adv_metrics['MAE']

import os
import torch
import random
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

from data.dataset import PolypDataset
from src.training_utils import (
    setup_training,
    train_one_epoch,
    validate_and_evaluate,
)

def run_two_stage_training(config, log_dir, checkpoint_dir, train_image_ids, val_image_ids, fold_num=None):
    """Orchestrates a two-stage training and validation loop."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, _, _ = setup_training(config, device)

    model_name = config.get('model_name')
    warmup_epochs = config.get('warmup_epochs', 10)
    total_epochs = config.get('epochs', 50)
    initial_lr = float(config.get('learning_rate', 1e-4))
    finetune_lr_factor = float(config.get('finetune_lr_factor', 0.1))

    train_dataset = PolypDataset(
        train_image_ids, config['raw_data_dir'], config['train_size'], mode='train')

    val_dataset = PolypDataset(
        val_image_ids, config['raw_data_dir'], config['train_size'], mode='val')

    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4, pin_memory=True)

    val_loader = DataLoader(
        val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory=True)

    log_image_ids = random.sample(val_image_ids, min(5, len(val_image_ids)))

    best_iou = 0.0
    global_step = 0

    writer = SummaryWriter(os.path.join(
        log_dir, f"fold_{fold_num}" if fold_num is not None else "full_dataset"))

    print("\n----------------- Stage 1: Training Decoder (Backbone Frozen) -----------------")

    for param in model.backbone.parameters():
        param.requires_grad = False

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params, lr=initial_lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=warmup_epochs, eta_min=float(config.get('eta_min', 1e-6)))

    for epoch in range(warmup_epochs):
        avg_epoch_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, config, device, writer, epoch, global_step)

        val_loss, val_iou, val_iou_resized, s_measure, e_measure, w_fmeasure, mae = validate_and_evaluate(
            model, val_loader, val_dataset, config, device, writer, epoch, log_image_ids)

        print(
            f"Epoch {epoch+1}/{total_epochs} [Warmup]: Train Loss: {avg_epoch_loss:.4f}, Val Loss: {val_loss:.4f}, Val IoU (fixed): {val_iou:.4f}, Val IoU (resized): {val_iou_resized:.4f}")

        if val_iou_resized > best_iou:
            best_iou = val_iou_resized

        scheduler.step()

    print("\n----------------- Stage 2: Fine-tuning Entire Network -----------------")

    for param in model.backbone.parameters():
        param.requires_grad = True

    finetune_lr = initial_lr * finetune_lr_factor
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=finetune_lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=(total_epochs - warmup_epochs), eta_min=float(config.get('eta_min', 1e-6)) * config['fine_tune_lr_factor'])

    for epoch in range(warmup_epochs, total_epochs):
        avg_epoch_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, config, device, writer, epoch, global_step)

        val_loss, val_iou, val_iou_resized, s_measure, e_measure, w_fmeasure, mae = validate_and_evaluate(
            model, val_loader, val_dataset, config, device, writer, epoch, log_image_ids)

        print(
            f"Epoch {epoch+1}/{total_epochs} [Finetune]: Train Loss: {avg_epoch_loss:.4f}, Val Loss: {val_loss:.4f}, Val IoU (fixed): {val_iou:.4f}, Val IoU (resized): {val_iou_resized:.4f}")

        if val_iou_resized > best_iou:
            best_iou = val_iou_resized
            best_model_path = os.path.join(
                checkpoint_dir, f'best_model_fold_{fold_num}.pth' if fold_num is not None else 'best_model_full.pth')
            torch.save(model.state_dict(), best_model_path)
            print(
                f"New best model saved to {best_model_path} with Resized IoU: {best_iou:.4f}")

        latest_checkpoint_path = os.path.join(
            checkpoint_dir, f'latest_checkpoint_fold_{fold_num}.pth' if fold_num is not None else 'latest_checkpoint.pth')
        torch.save({
            'epoch': epoch,
            'global_step': global_step,
            'model_state_dict': model.state_dict(),
            'best_iou': best_iou,
        }, latest_checkpoint_path)

        scheduler.step()

    production_model_path = os.path.join(
        checkpoint_dir, 'production_model.pth')
    torch.save(model.state_dict(), production_model_path)
    print(f"Production model saved to {production_model_path}")

    writer.close()

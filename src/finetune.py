import os
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from src.utils.config_loader import load_config
from src.utils.image_list import get_image_names
from data.dataset import PolypDataset
from src.training_utils import (
    setup_training,
    train_one_epoch,
    validate_and_evaluate,
)


def main():
    config = load_config("configs/finetune_config.yaml")
    if not config:
        return

    print("\n-------------------- Finetune Configuration --------------------")
    log_params = ['model_name', 'learning_rate', 'optimizer', 'scheduler',
                  'batch_size', 'train_size', 'epochs', 'checkpoint_path', 'experiment_name']
    for param in log_params:
        if config.get(param) is not None:
            print(f"{param:>25}: {config.get(param)}")
    print("-------------------------------------------------------\n")

    run_timestamp = config.get(
        'experiment_name') or datetime.now().strftime("%Y%m%d_%H%M%S")

    log_dir = os.path.join('outputs', 'logs', str(run_timestamp))
    checkpoint_dir = os.path.join('outputs', 'checkpoints', str(run_timestamp))

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(f"Starting new finetune run: {run_timestamp}")
    print(f"Logs will be saved to: {log_dir}")
    print(f"Checkpoints will be saved to: {checkpoint_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- MODEL SETUP ---
    model, optimizer, scheduler = setup_training(config, device)
    checkpoint_path = config.get('checkpoint_path')
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading model from checkpoint: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        print("Warning: Checkpoint path not found. Training from scratch.")

    # --- DATA SETUP ---
    all_image_names = get_image_names(config['raw_data_dir'])
    train_dataset = PolypDataset(
        all_image_names, config['raw_data_dir'], config['train_size'], mode='train')
    all_val_image_names = get_image_names(config['validation_data_dir'])
    val_dataset = PolypDataset(
        all_val_image_names, config['validation_data_dir'], config['train_size'], mode='val')

    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(
        val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory=True)

    # --- TRAINING LOOP ---
    best_iou = 0.0
    global_step = 0
    writer = SummaryWriter(log_dir)

    for epoch in range(config.get('epochs', 50)):
        avg_epoch_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, config, device, writer, epoch, global_step)

        val_loss, val_iou, val_iou_resized, s_measure, e_measure, w_fmeasure, mae = validate_and_evaluate(
            model, val_loader, val_dataset, config, device, writer, epoch, all_image_names)

        print(
            f"Epoch {epoch+1}/{config.get('epochs', 50)} [Finetune]: Train Loss: {avg_epoch_loss:.4f}, Val Loss: {val_loss:.4f}, Val IoU (fixed): {val_iou:.4f}, Val IoU (resized): {val_iou_resized:.4f}")

        if val_iou_resized > best_iou:
            best_iou = val_iou_resized
            best_model_path = os.path.join(
                checkpoint_dir, 'best_model_finetuned.pth')
            torch.save(model.state_dict(), best_model_path)
            print(
                f"New best model saved to {best_model_path} with Resized IoU: {best_iou:.4f}")

        scheduler.step()

    writer.close()


if __name__ == "__main__":
    main()

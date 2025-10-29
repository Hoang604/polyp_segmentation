import os
import torch
import random
from sklearn.model_selection import KFold
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

from src.utils.image_list import get_image_names
from data.dataset import PolypDataset
from src.training_utils import (
    setup_training,
    resume_from_checkpoint,
    train_one_epoch,
    validate_and_evaluate,
)


def run_training_for_fold(config, fold, log_dir, checkpoint_dir):
    """Orchestrates the training and validation loop for a single fold."""
    print(f"\n----------------- Fold {fold} -----------------")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, optimizer, scheduler = setup_training(config, device)

    start_epoch, global_step, best_iou, _ = resume_from_checkpoint(
        config, model, optimizer, scheduler, device, fold_num=fold)

    if config.get('reset_scheduler_on_resume') and config.get('resume_run_timestamp'):
        print("INFO: Resetting scheduler and optimizer learning rate for fine-tuning.")

        # Set the optimizer's learning rate to the new starting LR
        for param_group in optimizer.param_groups:
            param_group['lr'] = float(config.get('new_learning_rate', 5e-6))

        # Create a new scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=(int(config.get('epochs', 50)) - start_epoch),
            eta_min=config.get('new_eta_min', 3e-6)
        )
        print(
            f"New scheduler created. T_max={int(config.get('epochs', 50)) - start_epoch}, new_lr={float(config.get('new_learning_rate', 5e-6))}, new_eta_min={config.get('new_eta_min', 3e-6)}")

    writer = SummaryWriter(os.path.join(log_dir, f"fold_{fold}"))

    all_image_names = get_image_names(
        os.path.join(config['raw_data_dir'], 'images'))

    kf = KFold(n_splits=config['fold'], shuffle=True, random_state=42)
    train_ids, val_ids = list(kf.split(all_image_names))[fold]
    train_image_ids = [all_image_names[i] for i in train_ids]

    val_image_ids = [all_image_names[i] for i in val_ids]

    log_image_ids = random.sample(val_image_ids, min(5, len(val_image_ids)))

    train_dataset = PolypDataset(
        train_image_ids, config['raw_data_dir'], config['train_size'], mode='train')

    validation_data_dir = config.get('validation_data_dir')

    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4, pin_memory=True)

    if validation_data_dir:
        val_dataset = PolypDataset(
            val_image_ids, validation_data_dir, config['train_size'], mode='val')
        val_loader = DataLoader(
            val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory=True)
    else:
        print("INFO: 'validation_data_dir' not found in config. Skipping validation for this fold.")
        val_loader = None

    for epoch in range(start_epoch, int(config.get('epochs', 50))):
        avg_epoch_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, config, device, writer, epoch, global_step)

        if val_loader:
            val_loss, val_iou, val_iou_resized, s_measure, e_measure, w_fmeasure, mae = validate_and_evaluate(
                model, val_loader, val_dataset, config, device, writer, epoch, log_image_ids)

            print(
                f"Epoch {epoch+1}: Train Loss: {avg_epoch_loss:.4f}, Val Loss: {val_loss:.4f}, Val IoU (fixed): {val_iou:.4f}, Val IoU (resized): {val_iou_resized:.4f}")
            print(
                f"           Advanced Metrics -> S-measure: {s_measure:.4f}, E-measure: {e_measure:.4f}, wF-measure: {w_fmeasure:.4f}, MAE: {mae:.4f}")

            if val_iou_resized > best_iou:
                best_iou = val_iou_resized
                best_model_path = os.path.join(
                    checkpoint_dir, f'best_model_fold_{fold}.pth')
                torch.save(model.state_dict(), best_model_path)
                print(
                    f"New best model saved to {best_model_path} with Resized IoU: {best_iou:.4f}")
        else:
            # If no validation is performed, just log the training loss
            print(f"Epoch {epoch+1}: Train Loss: {avg_epoch_loss:.4f}")

        latest_checkpoint_path = os.path.join(
            checkpoint_dir, f'latest_checkpoint_fold_{fold}.pth')
        torch.save({
            'epoch': epoch,
            'global_step': global_step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_iou': best_iou,
        }, latest_checkpoint_path)

        scheduler.step()

    writer.close()


def run_training_on_full_dataset(config, log_dir, checkpoint_dir):
    """Orchestrates the training loop on the entire dataset for production."""
    print(f"\n----------------- Training on Full Dataset -----------------")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, optimizer, scheduler = setup_training(config, device)

    start_epoch, global_step, best_iou, _ = resume_from_checkpoint(
        config, model, optimizer, scheduler, device)

    if config.get('reset_scheduler_on_resume') and config.get('resume_run_timestamp'):
        print("INFO: Resetting scheduler and optimizer learning rate for fine-tuning.")

        # Set the optimizer's learning rate to the new starting LR
        for param_group in optimizer.param_groups:
            param_group['lr'] = float(config.get('new_learning_rate', 5e-6))

        # Create a new scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=(int(config.get('epochs', 50)) - start_epoch),
            eta_min=float(config.get('new_eta_min', 3e-6))
        )
        print(
            f"New scheduler created. T_max={int(config.get('epochs', 50)) - start_epoch}, new_lr={float(config.get('new_learning_rate', 5e-6))}, new_eta_min={config.get('new_eta_min', 3e-6)}")

    writer = SummaryWriter(os.path.join(log_dir, "full_dataset"))

    train_image_ids = get_image_names(
        os.path.join(config['raw_data_dir'], 'images'))
    print(f"Total training images: {len(train_image_ids)}")

    train_dataset = PolypDataset(
        train_image_ids, config['raw_data_dir'], config['train_size'], mode='train')

    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0, pin_memory=True)

    validation_data_dir = config.get('validation_data_dir')

    if validation_data_dir:
        val_image_ids = get_image_names(
            os.path.join(validation_data_dir, 'images'))
        print(f"Total validation images: {len(val_image_ids)}")

        val_dataset = PolypDataset(
            val_image_ids, validation_data_dir, config['train_size'], mode='val')
        val_loader = DataLoader(
            val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory=True)
        log_image_ids = random.sample(
            val_image_ids, min(10, len(val_image_ids)))
    else:
        print("INFO: 'validation_data_dir' not found in config. Skipping validation.")
        val_loader = None

    for epoch in range(start_epoch, int(config.get('epochs', 50))):
        avg_epoch_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, config, device, writer, epoch, global_step)

        if val_loader:
            val_loss, val_iou, val_iou_resized, s_measure, e_measure, w_fmeasure, mae = validate_and_evaluate(
                model, val_loader, val_dataset, config, device, writer, epoch, log_image_ids)

            print(
                f"Epoch {epoch+1}: Train Loss: {avg_epoch_loss:.4f}, Val Loss: {val_loss:.4f}, Val IoU (fixed): {val_iou:.4f}, Val IoU (resized): {val_iou_resized:.4f}")
            print(
                f"           Advanced Metrics -> S-measure: {s_measure:.4f}, E-measure: {e_measure:.4f}, wF-measure: {w_fmeasure:.4f}, MAE: {mae:.4f}")

            if val_iou_resized > best_iou:
                best_iou = val_iou_resized
                best_model_path = os.path.join(
                    checkpoint_dir, 'best_model_full.pth')
                torch.save(model.state_dict(), best_model_path)
                print(
                    f"New best model saved to {best_model_path} with Resized IoU: {best_iou:.4f}")
        else:
            # If no validation is performed, just log the training loss
            print(f"Epoch {epoch+1}: Train Loss: {avg_epoch_loss:.4f}")

        latest_checkpoint_path = os.path.join(
            checkpoint_dir, 'latest_checkpoint.pth')
        torch.save({
            'epoch': epoch,
            'global_step': global_step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_iou': best_iou,
        }, latest_checkpoint_path)

        scheduler.step()
        best_model_path = os.path.join(checkpoint_dir, 'best_model_full.pth')
        torch.save(model.state_dict(), best_model_path)
        print(f"Saved final model to {best_model_path}")

    production_model_path = os.path.join(
        checkpoint_dir, 'production_model.pth')
    torch.save(model.state_dict(), production_model_path)
    print(f"Production model saved to {production_model_path}")

    writer.close()

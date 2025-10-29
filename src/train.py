from src.utils.config_loader import load_config
from src.utils.image_list import get_image_names
from datetime import datetime
import os
from sklearn.model_selection import KFold

from src.training_strategies.standard_training import run_training_for_fold, run_training_on_full_dataset
from src.training_strategies.two_stage_training import run_two_stage_training

def main():
    config = load_config("configs/train_config.yaml")
    if not config:
        return

    print("\n-------------------- Configuration --------------------")
    log_params = ['model_name', 'learning_rate', 'optimizer', 'scheduler',
                  'batch_size', 'train_size', 'epochs', 'resume_run_timestamp', 'raw_data_dir', 'augmented_data_dir', 'gradient_clip', 'two_stage_training', 'warmup_epochs', 'finetune_lr_factor', 'iou_threshold', 'resume_run_timestamp', 'experiment_name']
    for param in log_params:
        if config.get(param) is not None:
            print(f"{param:>25}: {config.get(param)}")
    print("-------------------------------------------------------\n")

    run_timestamp = config.get('resume_run_timestamp') or \
        config.get('experiment_name') or \
        datetime.now().strftime("%Y%m%d_%H%M%S")

    log_dir = os.path.join('outputs', 'logs', str(run_timestamp))
    checkpoint_dir = os.path.join('outputs', 'checkpoints', str(run_timestamp))

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    if config.get('resume_run_timestamp'):
        print(f"Resuming run: {run_timestamp}")
    else:
        print(f"Starting new run: {run_timestamp}")
    print(f"Logs will be saved to: {log_dir}")
    print(f"Checkpoints will be saved to: {checkpoint_dir}")

    # --- DATA SETUP ---
    all_image_names = get_image_names(
        os.path.join(config['raw_data_dir'], 'name.txt'))

    # --- TRAINING EXECUTION ---
    if config.get('two_stage_training'):
        print("Initiating Two-Stage Training...")
        num_folds = config.get('fold')

        # Create the full list of augmented training images once
        augmented_train_ids = []
        for orig_id in all_image_names:
            base_name = os.path.splitext(orig_id)[0]
            for i in range(1, 11):
                aug_name = f"{base_name}_aug_{i}.jpg"
                augmented_train_ids.append(aug_name)

        if not num_folds or num_folds in [0, 1]:
            print("Running on full dataset.")
            run_two_stage_training(
                config, log_dir, checkpoint_dir, augmented_train_ids, all_image_names)
        else:
            kf = KFold(n_splits=num_folds, shuffle=True, random_state=42)
            for fold_num, (train_idx, val_idx) in enumerate(kf.split(all_image_names)):
                print(f"\n----------------- Fold {fold_num} -----------------")
                train_orig_ids = [all_image_names[i] for i in train_idx]
                val_image_ids = [all_image_names[i] for i in val_idx]

                # Create augmented list for this fold
                fold_augmented_train_ids = []
                for orig_id in train_orig_ids:
                    base_name = os.path.splitext(orig_id)[0]
                    for i in range(1, 11):
                        fold_augmented_train_ids.append(
                            f"{base_name}_aug_{i}.jpg")

                run_two_stage_training(config, log_dir, checkpoint_dir,
                                       fold_augmented_train_ids, val_image_ids, fold_num=fold_num)

    else:
        print("Initiating Standard Training...")
        num_folds = config.get('fold')
        if not num_folds or num_folds in [0, 1]:
            run_training_on_full_dataset(config, log_dir, checkpoint_dir)
        else:
            train_fold = config.get('train_fold', 'all')
            if train_fold == 'all':
                folds_to_run = range(num_folds)
            else:
                if not isinstance(train_fold, list):
                    raise TypeError(
                        f"'train_fold' must be a list of integers, but got {type(train_fold)}")
                folds_to_run = train_fold

            for fold_num in folds_to_run:
                if fold_num >= num_folds:
                    print(
                        f"Warning: Fold number {fold_num} is out of range (total folds: {num_folds}). Skipping.")
                    continue
                run_training_for_fold(
                    config, fold_num, log_dir, checkpoint_dir)


if __name__ == "__main__":
    main()

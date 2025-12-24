import sys
import os
import torch
import glob
import logging
from datetime import datetime
from copy import deepcopy

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.lightweight_auravit import LightweightAuraViT
from src.utils.losses import StableLoss
from src.utils.general import setup_logging, count_parameters
from src.data.splitting import create_global_test_set_first, split_data_by_patient
from src.data.transforms import create_transforms, MultiDatasetWrapper
from src.federated.utils import (
    ClientDriftDetector, AdaptiveFederatedLRScheduler, compute_dynamic_epochs, 
    split_large_clients_adaptive
)
from src.federated.client import client_update_enhanced
from src.federated.server import select_clients_for_round, adaptive_weighted_average_improved
from src.federated.monitoring import FederatedTrainingMonitor, CheckpointManager

from monai.data import Dataset, DataLoader, decollate_batch
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete, Activations, Compose
import numpy as np

def main():
    # Configuration
    DATA_DIR = "/teamspace/studios/this_studio/lung/processed-NSCLC-Radiomics"
    IMAGE_DIR = os.path.join(DATA_DIR, "images")
    MASK_DIR = os.path.join(DATA_DIR, "masks")
    CHECKPOINT_DIR = "checkpoints_federated"
    
    # Params
    COMM_ROUNDS = 200
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-3
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger = setup_logging(os.path.join(CHECKPOINT_DIR, "federated_training.log"))
    logger.info("Starting Federated Learning...")
    
    # Data Prep
    image_files = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.png")))
    mask_files = sorted(glob.glob(os.path.join(MASK_DIR, "*.png")))
    
    if not image_files:
        logger.error(f"No images found in {IMAGE_DIR}. Please check config.")
        return

    data = [{"image": img, "label": mask} for img, mask in zip(image_files, mask_files)]
    dataset_clients_raw = [("NSCLC", data)]
    
    # Global Test Split
    client_train_val_data, global_test_data = create_global_test_set_first(dataset_clients_raw)
    
    # Virtual Clients
    virtual_clients = split_large_clients_adaptive(client_train_val_data, max_client_size=1300)
    logger.info(f"Created {len(virtual_clients)} virtual clients.")
    
    # Model Config
    model_config = {
        "image_size": 256, "num_layers": 8, "hidden_dim": 512, "mlp_dim": 2048,
        "num_heads": 8, "dropout_rate": 0.1, "patch_size": 16, "num_channels": 1,
        "num_patches": (256 // 16) ** 2
    }
    
    # Initialize
    global_model = LightweightAuraViT(model_config).to(DEVICE)
    loss_function = StableLoss()
    monitor = FederatedTrainingMonitor()
    checkpoint_manager = CheckpointManager(CHECKPOINT_DIR)
    
    lr_scheduler = AdaptiveFederatedLRScheduler(
        base_lr=LEARNING_RATE, warmup_rounds=5, max_rounds=COMM_ROUNDS
    )
    
    # Client Loaders
    client_loaders = []
    client_names = []
    
    for name, data, src_ds in virtual_clients:
        train, val, _ = split_data_by_patient(data, test_size=0, val_size=0.1)
        if not train: continue
        
        train_ds = Dataset(data=train, transform=create_transforms(model_config, is_train=True))
        val_ds = Dataset(data=val, transform=create_transforms(model_config, is_train=False))
        
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
        
        client_loaders.append({'train': train_loader, 'val': val_loader, 'size': len(train)})
        client_names.append(name)

    # Training Loop
    best_metric = -1
    
    for round_num in range(COMM_ROUNDS):
        logger.info(f"Round {round_num + 1}/{COMM_ROUNDS}")
        current_lr = lr_scheduler.get_lr()
        
        # Select Clients
        selected_clients = select_clients_for_round(client_names)
        
        local_weights = []
        local_sizes = []
        val_metrics = []
        
        for client_name in selected_clients:
            idx = client_names.index(client_name)
            loaders = client_loaders[idx]
            
            logger.info(f"Training client {client_name}")
            
            local_model = deepcopy(global_model)
            optimizer = torch.optim.AdamW(local_model.parameters(), lr=lr_scheduler.get_client_lr(client_name, loaders['size']))
            
            epochs = compute_dynamic_epochs(loaders['size'])
            
            trained_model, _ = client_update_enhanced(
                client_name, local_model, global_model, optimizer, loaders['train'],
                epochs, DEVICE, mu=0.01, scaler=torch.cuda.amp.GradScaler(),
                loss_function=loss_function, grad_clip_norm=0.5
            )
            
            # Validation
            trained_model.eval()
            dice_metric = DiceMetric(include_background=True, reduction="mean")
            post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
            
            with torch.no_grad():
                for batch in loaders['val']:
                    inputs, labels = batch["image"].to(DEVICE), batch["label"].to(DEVICE)
                    outputs = trained_model(inputs)
                    outputs_post = [post_pred(i) for i in decollate_batch(outputs)]
                    dice_metric(y_pred=outputs_post, y=labels)
            
            val_dice = dice_metric.aggregate().item()
            val_metrics.append(val_dice)
            local_weights.append(trained_model.state_dict())
            local_sizes.append(loaders['size'])
            
            # Clean up
            del local_model, optimizer, trained_model
            torch.cuda.empty_cache()
            
        # Aggregation
        if local_weights:
            new_weights = adaptive_weighted_average_improved(
                local_weights, local_sizes, global_model, [], 0.3, val_metrics
            )
            global_model.load_state_dict(new_weights)
        
        lr_scheduler.step()
        
        avg_val_dice = np.mean(val_metrics) if val_metrics else 0
        logger.info(f"Round Validation Dice: {avg_val_dice:.4f}")
        
        if avg_val_dice > best_metric:
            best_metric = avg_val_dice
            checkpoint_manager.save({'model_state_dict': global_model.state_dict()}, round_num, is_best=True)

if __name__ == "__main__":
    main()

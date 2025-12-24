import sys
import os
import torch
import glob
import logging
from copy import deepcopy
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.lightweight_auravit import LightweightAuraViT
from src.utils.losses import StableLoss
from src.utils.general import setup_logging
from src.data.splitting import create_global_test_set_first, split_data_by_patient
from src.data.transforms import create_transforms
from src.federated.utils import AdaptiveFederatedLRScheduler, compute_dynamic_epochs, split_large_clients_adaptive
from src.federated.client import client_update_enhanced
from src.federated.server import select_clients_for_round, adaptive_weighted_average_improved
from src.federated.monitoring import CheckpointManager

from monai.data import Dataset, DataLoader, decollate_batch
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete, Activations, Compose

def main():
    # Config
    DATA_DIR = "/teamspace/studios/this_studio/lung/processed-NSCLC-Radiomics"
    IMAGE_DIR = os.path.join(DATA_DIR, "images")
    MASK_DIR = os.path.join(DATA_DIR, "masks")
    CHECKPOINT_DIR = "checkpoints_ensemble"
    
    COMM_ROUNDS = 200
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-3
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger = setup_logging(os.path.join(CHECKPOINT_DIR, "ensemble_training.log"))
    logger.info("Starting Federated Ensemble Learning...")
    
    # Data Prep
    image_files = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.png")))
    mask_files = sorted(glob.glob(os.path.join(MASK_DIR, "*.png")))
    data = [{"image": img, "label": mask} for img, mask in zip(image_files, mask_files)]
    dataset_clients_raw = [("NSCLC", data)]
    
    client_train_val_data, global_test_data = create_global_test_set_first(dataset_clients_raw)
    virtual_clients = split_large_clients_adaptive(client_train_val_data, max_client_size=1300)
    
    model_config = {
        "image_size": 256, "num_layers": 8, "hidden_dim": 512, "mlp_dim": 2048,
        "num_heads": 8, "dropout_rate": 0.1, "patch_size": 16, "num_channels": 1,
        "num_patches": (256 // 16) ** 2
    }
    
    # Initialize Two Models for Bagging
    model1 = LightweightAuraViT(model_config).to(DEVICE)
    model2 = LightweightAuraViT(model_config).to(DEVICE)
    loss_function = StableLoss()
    checkpoint_manager = CheckpointManager(CHECKPOINT_DIR)
    
    lr_scheduler1 = AdaptiveFederatedLRScheduler(LEARNING_RATE, 5, COMM_ROUNDS)
    lr_scheduler2 = AdaptiveFederatedLRScheduler(LEARNING_RATE, 5, COMM_ROUNDS)
    
    # Client Loaders
    client_loaders = []
    client_names = []
    
    for name, data, src_ds in virtual_clients:
        train, val, _ = split_data_by_patient(data, test_size=0, val_size=0.1)
        if not train: continue
        
        train_ds = Dataset(data=train, transform=create_transforms(model_config, is_train=True))
        val_ds = Dataset(data=val, transform=create_transforms(model_config, is_train=False))
        
        client_loaders.append({
            'train': DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True),
            'val': DataLoader(val_ds, batch_size=1, shuffle=False),
            'size': len(train)
        })
        client_names.append(name)
        
    best_ensemble_dice = -1
    
    for round_num in range(COMM_ROUNDS):
        logger.info(f"Round {round_num + 1}/{COMM_ROUNDS}")
        
        # Select independent subsets of clients (Bagging)
        clients_m1 = select_clients_for_round(client_names)
        clients_m2 = select_clients_for_round(client_names) # Independent selection
        
        active_clients = list(set(clients_m1 + clients_m2))
        
        updates_m1, sizes_m1, metrics_m1 = [], [], []
        updates_m2, sizes_m2, metrics_m2 = [], [], []
        
        for client_name in active_clients:
            idx = client_names.index(client_name)
            loaders = client_loaders[idx]
            epochs = compute_dynamic_epochs(loaders['size'])
            
            # Train Model 1
            if client_name in clients_m1:
                local_m1 = deepcopy(model1)
                opt1 = torch.optim.AdamW(local_m1.parameters(), lr=lr_scheduler1.get_client_lr(client_name, loaders['size']))
                trained_m1, _ = client_update_enhanced(client_name, local_m1, model1, opt1, loaders['train'], epochs, DEVICE, 0.01, torch.cuda.amp.GradScaler(), loss_function, 0.5)
                
                # Val
                trained_m1.eval()
                dice_metric = DiceMetric(include_background=True, reduction="mean")
                post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
                with torch.no_grad():
                    for batch in loaders['val']:
                        outputs = trained_m1(batch["image"].to(DEVICE))
                        dice_metric(y_pred=[post_pred(i) for i in decollate_batch(outputs)], y=batch["label"].to(DEVICE))
                
                metrics_m1.append(dice_metric.aggregate().item())
                updates_m1.append(trained_m1.state_dict())
                sizes_m1.append(loaders['size'])
                del local_m1, opt1, trained_m1
            
            # Train Model 2
            if client_name in clients_m2:
                local_m2 = deepcopy(model2)
                opt2 = torch.optim.AdamW(local_m2.parameters(), lr=lr_scheduler2.get_client_lr(client_name, loaders['size']))
                trained_m2, _ = client_update_enhanced(client_name, local_m2, model2, opt2, loaders['train'], epochs, DEVICE, 0.01, torch.cuda.amp.GradScaler(), loss_function, 0.5)
                
                # Val
                trained_m2.eval()
                dice_metric = DiceMetric(include_background=True, reduction="mean")
                post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
                with torch.no_grad():
                    for batch in loaders['val']:
                        outputs = trained_m2(batch["image"].to(DEVICE))
                        dice_metric(y_pred=[post_pred(i) for i in decollate_batch(outputs)], y=batch["label"].to(DEVICE))
                
                metrics_m2.append(dice_metric.aggregate().item())
                updates_m2.append(trained_m2.state_dict())
                sizes_m2.append(loaders['size'])
                del local_m2, opt2, trained_m2
            
            torch.cuda.empty_cache()
            
        # Aggregate
        if updates_m1:
            w1 = adaptive_weighted_average_improved(updates_m1, sizes_m1, model1, [], 0.3, metrics_m1)
            model1.load_state_dict(w1)
        if updates_m2:
            w2 = adaptive_weighted_average_improved(updates_m2, sizes_m2, model2, [], 0.3, metrics_m2)
            model2.load_state_dict(w2)
            
        lr_scheduler1.step()
        lr_scheduler2.step()
        
        # Ensemble Evaluation (Simulated on validation set of one client for brevity here)
        # In real scenario, evaluate on global test set
        avg_dice_m1 = np.mean(metrics_m1) if metrics_m1 else 0
        avg_dice_m2 = np.mean(metrics_m2) if metrics_m2 else 0
        ensemble_score = (avg_dice_m1 + avg_dice_m2) / 2 # simplified proxy
        
        logger.info(f"Round M1 Dice: {avg_dice_m1:.4f}, M2 Dice: {avg_dice_m2:.4f}")
        
        if ensemble_score > best_ensemble_dice:
            best_ensemble_dice = ensemble_score
            checkpoint_manager.save({
                'model1': model1.state_dict(),
                'model2': model2.state_dict()
            }, round_num, is_best=True)

if __name__ == "__main__":
    main()

import sys
import os
import torch
import glob
import logging
from copy import deepcopy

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

from monai.data import Dataset, DataLoader
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete, Activations, Compose

def freeze_encoder(model):
    logger = logging.getLogger(__name__)
    logger.info("Freezing Encoder layers...")
    prefixes = ['patch_embed', 'pos_embed', 'trans_encoder_layers', 'skip_norms']
    for name, param in model.named_parameters():
        if any(p in name for p in prefixes):
            param.requires_grad = False
    return model

def unfreeze_all(model):
    logging.getLogger(__name__).info("Unfreezing all layers...")
    for param in model.parameters():
        param.requires_grad = True
    return model

def main():
    # Config
    DATA_DIR = "/teamspace/studios/this_studio/lung/processed-NSCLC-Radiomics"
    IMAGE_DIR = os.path.join(DATA_DIR, "images")
    MASK_DIR = os.path.join(DATA_DIR, "masks")
    PRETRAINED_PATH = "pretrained_model.pth" # PLACEHOLDER
    CHECKPOINT_DIR = "checkpoints_transfer"
    
    COMM_ROUNDS = 200
    BATCH_SIZE = 8
    LEARNING_RATE = 5e-4
    UNFREEZE_ROUND = 50
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger = setup_logging(os.path.join(CHECKPOINT_DIR, "transfer_training.log"))
    logger.info("Starting Federated Transfer Learning...")
    
    # Data (Similar setup)
    image_files = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.png")))
    mask_files = sorted(glob.glob(os.path.join(MASK_DIR, "*.png")))
    data = [{"image": img, "label": mask} for img, mask in zip(image_files, mask_files)]
    dataset_clients_raw = [("NSCLC", data)]
    
    client_train_val_data, _ = create_global_test_set_first(dataset_clients_raw)
    virtual_clients = split_large_clients_adaptive(client_train_val_data, max_client_size=1300)
    
    model_config = {
        "image_size": 256, "num_layers": 8, "hidden_dim": 512, "mlp_dim": 2048,
        "num_heads": 8, "dropout_rate": 0.1, "patch_size": 16, "num_channels": 1,
        "num_patches": (256 // 16) ** 2
    }
    
    # Initialize
    global_model = LightweightAuraViT(model_config).to(DEVICE)
    
    # Load Pretrained
    if os.path.exists(PRETRAINED_PATH):
        ckpt = torch.load(PRETRAINED_PATH, map_location=DEVICE)
        global_model.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=False)
        logger.info("Loaded pretrained weights.")
    else:
        logger.warning("Pretrained model not found, starting random.")
    
    # Freeze Encoder
    global_model = freeze_encoder(global_model)
    
    loss_function = StableLoss()
    checkpoint_manager = CheckpointManager(CHECKPOINT_DIR)
    lr_scheduler = AdaptiveFederatedLRScheduler(LEARNING_RATE, 5, COMM_ROUNDS)
    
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

    for round_num in range(COMM_ROUNDS):
        logger.info(f"Round {round_num + 1}/{COMM_ROUNDS}")
        
        # Unfreeze check
        if round_num == UNFREEZE_ROUND:
            global_model = unfreeze_all(global_model)
            lr_scheduler.base_lr *= 0.5 # Lower LR for fine-tuning
        
        selected_clients = select_clients_for_round(client_names)
        
        local_weights = []
        local_sizes = []
        val_metrics = []
        
        for client_name in selected_clients:
            idx = client_names.index(client_name)
            loaders = client_loaders[idx]
            epochs = compute_dynamic_epochs(loaders['size'])
            
            local_model = deepcopy(global_model)
            
            # Filter trainable params
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, local_model.parameters()), 
                lr=lr_scheduler.get_client_lr(client_name, loaders['size'])
            )
            
            trained_model, _ = client_update_enhanced(
                client_name, local_model, global_model, optimizer, loaders['train'],
                epochs, DEVICE, 0.05, torch.cuda.amp.GradScaler(), loss_function, 1.0
            )
            
            # Validation
            trained_model.eval()
            dice_metric = DiceMetric(include_background=True, reduction="mean")
            post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
            with torch.no_grad():
                for batch in loaders['val']:
                    outputs = trained_model(batch["image"].to(DEVICE))
                    dice_metric(y_pred=[post_pred(i) for i in decollate_batch(outputs)], y=batch["label"].to(DEVICE))
            
            val_dice = dice_metric.aggregate().item()
            val_metrics.append(val_dice)
            local_weights.append(trained_model.state_dict())
            local_sizes.append(loaders['size'])
            
            del local_model, optimizer, trained_model
            torch.cuda.empty_cache()
            
        # Aggregate
        if local_weights:
            new_weights = adaptive_weighted_average_improved(
                local_weights, local_sizes, global_model, [], 0.4, val_metrics
            )
            global_model.load_state_dict(new_weights)
            
        lr_scheduler.step()
        
        avg_dice = np.mean(val_metrics) if val_metrics else 0
        logger.info(f"Round Validation Dice: {avg_dice:.4f}")
        checkpoint_manager.save({'model_state_dict': global_model.state_dict()}, round_num)

if __name__ == "__main__":
    main()

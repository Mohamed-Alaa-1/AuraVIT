import sys
import os
import torch
import glob
import logging
from sklearn.model_selection import train_test_split
from monai.data import Dataset, DataLoader, decollate_batch
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete, Activations, Compose
from tqdm import tqdm
from torch.cuda.amp import GradScaler, autocast

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.lightweight_auravit import LightweightAuraViT
from src.models.stable_auravit import StableEnhancedAuraViT
from src.utils.losses import StableLoss
from src.utils.scheduler import StableLRScheduler
from src.utils.general import setup_logging, check_gradients
from src.data.transforms import create_transforms

def main():
    # Config
    DATA_DIR = "/teamspace/studios/this_studio/lung/processed-NSCLC-Radiomics"
    IMAGE_DIR = os.path.join(DATA_DIR, "images")
    MASK_DIR = os.path.join(DATA_DIR, "masks")
    MODEL_TYPE = "lightweight" # or "stable"
    
    BATCH_SIZE = 8
    LEARNING_RATE = 3e-4
    MAX_EPOCHS = 200
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger = setup_logging("centralized_training.log")
    
    # Model Setup
    model_config = {
        "image_size": 256, "num_layers": 8 if MODEL_TYPE=="lightweight" else 12, 
        "hidden_dim": 512 if MODEL_TYPE=="lightweight" else 768, 
        "mlp_dim": 2048 if MODEL_TYPE=="lightweight" else 3072,
        "num_heads": 8 if MODEL_TYPE=="lightweight" else 12, 
        "dropout_rate": 0.1, "patch_size": 16, "num_channels": 1,
        "num_patches": (256 // 16) ** 2
    }
    
    if MODEL_TYPE == "lightweight":
        model = LightweightAuraViT(model_config).to(DEVICE)
    else:
        model = StableEnhancedAuraViT(model_config).to(DEVICE)
        
    logger.info(f"Initialized {MODEL_TYPE} model on {DEVICE}")
    
    # Data
    image_files = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.png")))
    mask_files = sorted(glob.glob(os.path.join(MASK_DIR, "*.png")))
    data = [{"image": img, "label": mask} for img, mask in zip(image_files, mask_files)]
    
    train_files, val_files = train_test_split(data, test_size=0.2, random_state=42)
    
    train_ds = Dataset(data=train_files, transform=create_transforms(model_config, is_train=True))
    val_ds = Dataset(data=val_files, transform=create_transforms(model_config, is_train=False))
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    
    # Training
    loss_function = StableLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = StableLRScheduler(optimizer, LEARNING_RATE, warmup_epochs=10, max_epochs=MAX_EPOCHS)
    scaler = GradScaler()
    
    best_dice = -1
    
    for epoch in range(MAX_EPOCHS):
        model.train()
        epoch_loss = 0
        step = 0
        current_lr = scheduler.step()
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            inputs, labels = batch["image"].to(DEVICE), batch["label"].to(DEVICE)
            
            optimizer.zero_grad()
            with autocast():
                outputs = model(inputs)
                loss = loss_function(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            step += 1
            
        # Validation
        model.eval()
        dice_metric = DiceMetric(include_background=True, reduction="mean")
        post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
        
        with torch.no_grad():
            for batch in val_loader:
                inputs, labels = batch["image"].to(DEVICE), batch["label"].to(DEVICE)
                outputs = model(inputs)
                outputs_post = [post_pred(i) for i in decollate_batch(outputs)]
                dice_metric(y_pred=outputs_post, y=labels)
        
        val_dice = dice_metric.aggregate().item()
        
        logger.info(f"Epoch {epoch+1}: Loss={epoch_loss/step:.4f}, ValDice={val_dice:.4f}, LR={current_lr:.6f}")
        
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), f"best_model_{MODEL_TYPE}.pth")
            logger.info("New best model saved")

if __name__ == "__main__":
    main()

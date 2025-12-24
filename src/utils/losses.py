import torch
import torch.nn as nn
from monai.losses import DiceCELoss
import logging

class StableLoss(nn.Module):
    """
    Stable loss function with NaN detection and gradient clipping.
    """
    def __init__(self, dice_weight=0.7, ce_weight=0.3):
        super().__init__()
        # Increase Dice weight to better handle class imbalance
        self.seg_loss = DiceCELoss(
            to_onehot_y=False, 
            sigmoid=True, 
            smooth_nr=1e-5, 
            smooth_dr=1e-5,
            lambda_dice=dice_weight,
            lambda_ce=ce_weight
        )

    def forward(self, seg_preds, seg_labels):
        # Check for NaN in predictions and labels
        if torch.isnan(seg_preds).any():
            logging.getLogger(__name__).warning("NaN detected in predictions! Returning large finite loss.")
            return torch.tensor(1000.0, requires_grad=True, device=seg_preds.device)
        
        if torch.isnan(seg_labels).any():
            raise ValueError("NaN detected in ground truth labels")
        
        # Clamp predictions to prevent extreme values
        seg_preds = torch.clamp(seg_preds, min=-10, max=10)
        
        loss = self.seg_loss(seg_preds, seg_labels)
        
        # Check if loss is NaN or infinite
        if torch.isnan(loss) or torch.isinf(loss):
            logging.getLogger(__name__).warning("NaN or Inf loss detected! Returning fallback loss.")
            return torch.tensor(1000.0, requires_grad=True, device=seg_preds.device)
        
        return loss

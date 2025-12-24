import json
import logging
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import torch

logger = logging.getLogger(__name__)

class FederatedTrainingMonitor:
    def __init__(self):
        self.round_metrics = []
        self.client_metrics = defaultdict(list)
        self.learning_rates = []
    
    def log_round(self, round_num, global_loss, global_dice, val_loss=None):
        self.round_metrics.append({
            'round': round_num,
            'train_loss': global_loss,
            'dice': global_dice,
            'val_loss': val_loss
        })
    
    def log_client(self, client_id, round_num, loss, dice=None):
        self.client_metrics[client_id].append({
            'round': round_num,
            'loss': loss,
            'dice': dice
        })
    
    def log_lr(self, round_num, lr):
        self.learning_rates.append({'round': round_num, 'lr': lr})
    
    def plot_training_curves(self, save_path='training_curves.png'):
        if not self.round_metrics:
            return
            
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        rounds = [m['round'] for m in self.round_metrics]
        
        # Dice
        dice = [m['dice'] for m in self.round_metrics]
        axes[0].plot(rounds, dice, 'g-')
        axes[0].set_title('Global Dice')
        axes[0].set_xlabel('Round')
        
        # Loss
        loss = [m['train_loss'] for m in self.round_metrics]
        axes[1].plot(rounds, loss, 'b-')
        axes[1].set_title('Global Loss')
        axes[1].set_xlabel('Round')
        
        # LR
        if self.learning_rates:
            lr_rounds = [m['round'] for m in self.learning_rates]
            lrs = [m['lr'] for m in self.learning_rates]
            axes[2].plot(lr_rounds, lrs, 'r-')
            axes[2].set_title('Learning Rate')
            axes[2].set_xlabel('Round')
            axes[2].set_yscale('log')
            
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
    
    def save_metrics(self, filepath='metrics.json'):
        metrics_data = {
            'round_metrics': self.round_metrics,
            'client_metrics': {k: v for k, v in self.client_metrics.items()},
            'learning_rates': self.learning_rates
        }
        with open(filepath, 'w') as f:
            json.dump(metrics_data, f, indent=4)

class CheckpointManager:
    def __init__(self, checkpoint_dir, max_checkpoints=5):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.max_checkpoints = max_checkpoints
    
    def save(self, checkpoint_data, round_num, is_best=False):
        try:
            latest_path = self.checkpoint_dir / "checkpoint_latest.pth"
            torch.save(checkpoint_data, latest_path)
            
            if is_best:
                best_path = self.checkpoint_dir / "checkpoint_best.pth"
                torch.save(checkpoint_data, best_path)
            
            # Simple rotation could be added here
            return True
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")
            return False
    
    def load_latest(self, device):
        path = self.checkpoint_dir / "checkpoint_latest.pth"
        if path.exists():
            return torch.load(path, map_location=device)
        return None

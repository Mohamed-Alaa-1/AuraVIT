import numpy as np
from collections import defaultdict
import logging
import math

logger = logging.getLogger(__name__)

class ClientDriftDetector:
    """
    Track and detect client drift.
    """
    def __init__(self, threshold=0.15, window_size=5):
        self.client_metrics = defaultdict(list)
        self.threshold = threshold
        self.window_size = window_size
        self.flagged_clients = set()
    
    def update(self, client_id, metric_value):
        self.client_metrics[client_id].append(metric_value)
        if len(self.client_metrics[client_id]) > self.window_size * 2:
            self.client_metrics[client_id] = self.client_metrics[client_id][-self.window_size * 2:]
    
    def detect_drift(self, client_id):
        if client_id not in self.client_metrics or len(self.client_metrics[client_id]) < self.window_size:
            return False
        
        recent_metrics = self.client_metrics[client_id][-self.window_size:]
        mean_metric = np.mean(recent_metrics)
        
        if len(self.client_metrics[client_id]) > self.window_size:
            previous_mean = np.mean(self.client_metrics[client_id][-2*self.window_size:-self.window_size])
            if previous_mean - mean_metric > self.threshold:
                self.flagged_clients.add(client_id)
                return True
        return False

class AdaptiveFederatedLRScheduler:
    """
    Adaptive learning rate with proper warmup and per-client adaptation.
    """
    def __init__(self, base_lr, warmup_rounds, max_rounds, min_lr=1e-6, 
                 mode='cosine', warmup_start_factor=0.1):
        self.base_lr = base_lr
        self.warmup_rounds = warmup_rounds
        self.max_rounds = max_rounds
        self.min_lr = min_lr
        self.mode = mode
        self.warmup_start_factor = warmup_start_factor
        self.current_round = 0
        self.client_lrs = {}
    
    def get_lr(self):
        if self.current_round < self.warmup_rounds:
            alpha = self.current_round / self.warmup_rounds
            lr = self.base_lr * (self.warmup_start_factor + (1 - self.warmup_start_factor) * alpha)
        else:
            progress = (self.current_round - self.warmup_rounds) / (self.max_rounds - self.warmup_rounds)
            if self.mode == 'cosine':
                lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
            else:
                lr = self.base_lr
        return max(self.min_lr, lr)
    
    def get_client_lr(self, client_id, client_size):
        base_lr = self.get_lr()
        size_factor = 1.0 / (1.0 + np.log10(max(1, client_size / 100)))
        adapted_lr = base_lr * (0.5 + 0.5 * size_factor)
        self.client_lrs[client_id] = adapted_lr
        return adapted_lr
    
    def step(self):
        self.current_round += 1
    
    def state_dict(self):
        return {'current_round': self.current_round, 'client_lrs': self.client_lrs}

    def load_state_dict(self, state_dict):
        self.current_round = state_dict.get('current_round', 0)
        self.client_lrs = state_dict.get('client_lrs', {})

def compute_dynamic_epochs(client_size, min_epochs=3, max_epochs=10, target_size=1000):
    if client_size >= target_size:
        return min_epochs
    else:
        return max(min_epochs, min(max_epochs, int(target_size / max(1, client_size))))

def determine_max_client_size(dataset_sizes, strategy='percentile', percentile=50):
    if strategy == 'percentile':
        max_size = int(np.percentile(dataset_sizes, percentile))
    else:
        max_size = int(np.mean(dataset_sizes))
    return max(100, min(max_size, max(dataset_sizes)))

def split_large_clients_adaptive(dataset_clients, max_client_size=None, strategy='percentile'):
    non_empty_datasets = [(name, data) for name, data in dataset_clients if len(data) > 0]
    
    if len(non_empty_datasets) == 0:
        return []
    
    if max_client_size is None:
        dataset_sizes = [len(data) for _, data in non_empty_datasets]
        max_client_size = determine_max_client_size(dataset_sizes, strategy=strategy)
    
    virtual_clients = []
    
    for dataset_name, data_dicts in non_empty_datasets:
        dataset_size = len(data_dicts)
        
        if dataset_size <= max_client_size:
            virtual_clients.append((f"{dataset_name}_c1", data_dicts, dataset_name))
        else:
            num_splits = math.ceil(dataset_size / max_client_size)
            shuffled_data = data_dicts.copy()
            np.random.shuffle(shuffled_data)
            splits = np.array_split(shuffled_data, num_splits)
            
            for i, split in enumerate(splits, 1):
                virtual_clients.append((f"{dataset_name}_c{i}", split.tolist(), dataset_name))
    
    return virtual_clients

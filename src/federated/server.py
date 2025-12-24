import torch
import numpy as np
import logging
from copy import deepcopy
import torch.nn.functional as F

logger = logging.getLogger(__name__)

def select_clients_for_round(client_names, min_participation=0.5, max_participation=1.0, 
                            client_performances=None, selection_strategy='random',
                            client_source_datasets=None, ensure_diversity=True):
    """
    Select clients for a communication round.
    """
    num_clients = len(client_names)
    min_selected = max(1, int(num_clients * min_participation))
    max_selected = max(min_selected, int(num_clients * max_participation))
    
    if selection_strategy == 'random':
        num_to_select = np.random.randint(min_selected, max_selected + 1)
        
        if ensure_diversity and client_source_datasets:
            unique_datasets = list(set(client_source_datasets))
            selected = []
            
            # Ensure dataset coverage
            for dataset in unique_datasets:
                dataset_clients = [name for name, src in zip(client_names, client_source_datasets) if src == dataset]
                if dataset_clients:
                    selected.append(np.random.choice(dataset_clients))
            
            remaining_needed = num_to_select - len(selected)
            if remaining_needed > 0:
                remaining_clients = [c for c in client_names if c not in selected]
                if remaining_clients:
                    additional = np.random.choice(
                        remaining_clients, 
                        size=min(remaining_needed, len(remaining_clients)), 
                        replace=False
                    )
                    selected.extend(additional)
        else:
            selected = np.random.choice(client_names, size=num_to_select, replace=False).tolist()
    
    elif selection_strategy == 'performance' and client_performances:
        # Sort by improvement (descending)
        # Simplified implementation
        selected = client_names[:max_selected]
    
    else:
        num_to_select = max_selected
        selected = client_names[:num_to_select]
    
    return selected

def adaptive_weighted_average_improved(w_states, s, global_model, local_models, 
                                       alpha, client_val_metrics=None):
    """
    Adaptive weighted averaging using validation metrics or parameter similarity.
    """
    total_samples = sum(s)
    w_avg = deepcopy(w_states[0])
    
    # Compute similarity weights
    if client_val_metrics:
        performance_weights = []
        for metric in client_val_metrics:
            performance_weights.append(max(0.0, metric))
        
        perf_sum = sum(performance_weights)
        if perf_sum > 0:
            performance_weights = [w / perf_sum for w in performance_weights]
        else:
            performance_weights = [1.0 / len(w_states)] * len(w_states)
    else:
        # Parameter similarity fallback
        similarity_weights = []
        # (Implementation omitted for brevity, fallback to uniform)
        performance_weights = [1.0 / len(w_states)] * len(w_states)
    
    # Combine with data size weights
    final_weights = []
    for i in range(len(w_states)):
        data_weight = s[i] / total_samples
        combined_weight = alpha * performance_weights[i] + (1 - alpha) * data_weight
        final_weights.append(combined_weight)
    
    # Normalize
    final_sum = sum(final_weights)
    normalized_weights = [fw / final_sum for fw in final_weights]
    
    # Aggregate
    for key in w_avg.keys():
        if w_avg[key].dtype.is_floating_point:
            w_avg[key] = torch.zeros_like(w_avg[key])
            for i in range(len(w_states)):
                w_avg[key] += w_states[i][key] * normalized_weights[i]
    
    return w_avg

import os
import numpy as np
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

def extract_patient_id(filename):
    """
    Extract patient ID from filename to prevent data leakage.
    """
    basename = os.path.basename(filename)
    name_without_ext = basename.rsplit('.', 1)[0]
    
    parts = name_without_ext.split('_')
    if len(parts) > 1:
        # Check if last part is digit (slice number)
        return '_'.join(parts[:-1]) if parts[-1].isdigit() else parts[0]
    return name_without_ext

def split_data_by_patient(data_dicts, test_size=0.2, val_size=0.125, random_state=42):
    """
    Split data ensuring no patient appears in multiple splits.
    """
    if len(data_dicts) == 0:
        logger.warning("Empty dataset provided to split_data_by_patient")
        return [], [], []
    
    patient_groups = defaultdict(list)
    for item in data_dicts:
        patient_id = extract_patient_id(item["image"])
        patient_groups[patient_id].append(item)
    
    patient_ids = list(patient_groups.keys())
    n_patients = len(patient_ids)
    
    if n_patients == 0:
        return [], [], []
    
    np.random.seed(random_state)
    np.random.shuffle(patient_ids)
    
    if test_size > 0:
        n_test = max(1, min(n_patients - 2, int(n_patients * test_size)))
    else:
        n_test = 0
    
    remaining_patients = n_patients - n_test
    
    if val_size > 0 and remaining_patients > 1:
        n_val = max(1, min(remaining_patients - 1, int(remaining_patients * val_size)))
    else:
        n_val = 0
    
    test_patients = patient_ids[:n_test]
    val_patients = patient_ids[n_test:n_test + n_val]
    train_patients = patient_ids[n_test + n_val:]
    
    train_data = [item for pid in train_patients for item in patient_groups[pid]]
    val_data = [item for pid in val_patients for item in patient_groups[pid]]
    test_data = [item for pid in test_patients for item in patient_groups[pid]]
    
    return train_data, val_data, test_data

def create_global_test_set_first(dataset_clients, test_size=0.2, random_state=42, min_train_patients=1):
    """
    Create global test set FIRST from all datasets, ensuring no patient overlap.
    """
    all_test_data = []
    client_train_val = []
    
    for dataset_name, data_dicts in dataset_clients:
        if len(data_dicts) == 0:
            continue
        
        patient_groups = defaultdict(list)
        for item in data_dicts:
            patient_id = extract_patient_id(item["image"])
            patient_groups[patient_id].append(item)
        
        patient_ids = list(patient_groups.keys())
        n_patients = len(patient_ids)
        
        if n_patients <= min_train_patients:
            train_val_data = data_dicts
            test_data = []
        else:
            np.random.seed(random_state)
            np.random.shuffle(patient_ids)
            
            n_test = max(1, min(n_patients - min_train_patients, int(n_patients * test_size)))
            test_patients = patient_ids[:n_test]
            train_val_patients = patient_ids[n_test:]
            
            test_data = [item for pid in test_patients for item in patient_groups[pid]]
            train_val_data = [item for pid in train_val_patients for item in patient_groups[pid]]
        
        all_test_data.extend([(dataset_name, item) for item in test_data])
        if len(train_val_data) > 0:
            client_train_val.append((dataset_name, train_val_data))
    
    return client_train_val, all_test_data

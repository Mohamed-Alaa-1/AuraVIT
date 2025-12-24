import torch
from monai.transforms import (
    LoadImaged, EnsureChannelFirstd, ScaleIntensityRangePercentilesd,
    NormalizeIntensityd, ScaleIntensityRanged, ResizeWithPadOrCropd,
    RandRotate90d, RandFlipd, RandAffined, RandGaussianNoised,
    RandScaleIntensityd, EnsureTyped, Compose
)
import numpy as np

class MultiDatasetWrapper(torch.utils.data.Dataset):
    """Wrapper dataset that applies correct transform per sample based on source dataset."""
    def __init__(self, data_with_sources, transforms_map):
        self.data = data_with_sources
        self.transforms_map = transforms_map
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        dataset_name, data_dict = self.data[idx]
        transform = self.transforms_map[dataset_name]
        return transform(data_dict)

def create_transforms(model_config, dataset_stats=None, dataset_name=None, is_train=True):
    """Create transforms with robust per-image normalization."""
    
    # Default stats if not provided
    if dataset_stats is None:
        dataset_stats = {}
    
    stats = dataset_stats.get(dataset_name, {'mean': 127.5, 'std': 127.5, 'p1': 0, 'p99': 255})
    
    base_transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        # Per-image z-score normalization (more robust to intensity differences)
        ScaleIntensityRangePercentilesd(
            keys=["image"],
            lower=1, upper=99,
            b_min=0.0, b_max=255.0,
            clip=True
        ),
        # Per-image normalization to zero mean, unit variance
        NormalizeIntensityd(keys=["image"], nonzero=False, channel_wise=True),
        ScaleIntensityRanged(keys=["label"], a_min=0, a_max=255, b_min=0.0, b_max=1.0, clip=True),
        ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=(model_config["image_size"], model_config["image_size"])),
    ]
    
    if is_train:
        base_transforms.extend([
            RandRotate90d(keys=["image", "label"], prob=0.3, max_k=3),
            RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.3),
            RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.3),
            RandAffined(
                keys=['image', 'label'], prob=0.3,
                translate_range=(5, 5), rotate_range=(np.pi / 36, np.pi / 36),
                scale_range=(0.05, 0.05), mode=('bilinear', 'nearest'),
            ),
            RandGaussianNoised(keys=["image"], prob=0.1, mean=0.0, std=0.02),
            RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.2),
        ])
    
    base_transforms.append(EnsureTyped(keys=["image", "label"], track_meta=False))
    
    return Compose(base_transforms)

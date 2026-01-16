# AuraViT Federated Learning Framework

A professional, modular framework for Federated Learning (FL) in medical image segmentation, featuring the **AuraViT** family of models. This repository implements centralized training, standard robust FL, Federated Ensemble Learning, and Federated Transfer Learning.

## Key Features

*   **Models:**
    *   **Lightweight AuraViT:** Efficient Hybrid CNN-Transformer for edge devices.
    *   **Stable Enhanced AuraViT:** High-capacity model with stability improvements.
*   **Federated Learning:**
    *   **Robust Data Handling:** Patient-level splitting, drift detection, and per-dataset normalization.
    *   **Adaptive Training:** Dynamic epochs, adaptive learning rates, and weighted aggregation.
    *   **Advanced Modes:** Federated Bagging (Ensemble) and Transfer Learning.

## Installation

1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Data Preparation
Ensure your dataset follows this structure and update the `DATA_DIR` in the scripts accordingly.
```
processed-NSCLC-Radiomics/
├── images/
│   ├── patient1.png
│   └── ...
└── masks/
    ├── patient1.png
    └── ...
```

### Training

**1. Centralized Training:**
Train a model on a single server (baseline).
```bash
python scripts/train_centralized.py
```

**2. Standard Federated Learning:**
Run the robust FL pipeline with virtual clients.
```bash
python scripts/train_federated.py
```

**3. Federated Ensemble Learning:**
Train two models simultaneously on disjoint client subsets.
```bash
python scripts/train_ensemble.py
```

**4. Federated Transfer Learning:**
Fine-tune a pre-trained model on clients with encoder freezing.
```bash
python scripts/train_transfer.py
```

## Project Structure

```
LungSeg-Federated/
├── src/
│   ├── models/          # AuraViT architectures
│   ├── federated/       # Client update, Server aggregation, FL Utils
│   ├── data/            # Transforms, Splitting logic
│   └── utils/           # Loss functions, Logging, Metrics
├── scripts/             # Entry points for training
│   ├── train_centralized.py
│   ├── train_federated.py
│   ├── train_ensemble.py
│   └── train_transfer.py
├── configs/             # Configuration files (optional extension)
└── requirements.txt
```

## License
MIT License

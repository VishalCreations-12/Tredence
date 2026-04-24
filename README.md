# Self-Pruning Neural Network (CIFAR-10)

This project trains a feedforward PyTorch network that prunes itself using learnable per-weight gates and L1 sparsity regularization on gate activations.

## Project Structure

```
self_pruning_nn/
├── train.py
├── model.py
├── utils.py
├── config.py
├── requirements.txt
├── report.md
├── README.md
└── outputs/
    ├── models/
    ├── plots/
    └── logs/
```

## Setup

1. Create and activate a Python environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python train.py
```

The training script automatically runs experiments for lambda values:

- `0.0001`
- `0.001`
- `0.01`

## Expected Outputs

- Best model checkpoints: `outputs/models/best_lambda_*.pt`
- Training log: `outputs/logs/train.log`
- Gate histogram: `outputs/plots/gate_distribution.png`
- Auto-generated report: `report.md`

## Sample Outcome Description

You should observe a trade-off:

- Smaller lambda typically yields higher accuracy and lower sparsity.
- Larger lambda drives more gates close to zero (higher sparsity), with possible accuracy drop.

The generated report includes a results table and observations.

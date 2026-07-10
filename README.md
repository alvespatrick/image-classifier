# Image Classifier

A convolutional neural network for classifying images from the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset, built with PyTorch.

## Overview

CIFAR-10 consists of 60,000 32x32 color images across 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). This project implements a small CNN to classify these images, with both a scripted training pipeline (`src/`) and exploratory Jupyter notebooks (`notebooks/`).

## Project Structure

```
.
├── data/                                   # CIFAR-10 dataset (downloaded automatically)
├── notebooks/
│   ├── PyTorch Cifar-10 Classifier.ipynb   # Exploratory notebook
│   ├── train_nn_cifar_10.ipynb             # End-to-end training walkthrough
│   ├── cifar_net.pt                        # Saved model checkpoint
│   └── model_cifar.pt                      # Saved model checkpoint
└── src/
    ├── model.py                            # CNN architecture (Net)
    ├── dataset.py                          # CIFAR10Dataset wrapper around torchvision
    ├── train.py                            # Training loop
    └── evaluate.py                         # Evaluation / accuracy metrics
```

## Model

`Net` (defined in `src/model.py`) is a simple CNN:

1. Conv2d (3 → 8 channels, 3x3 kernel) + ReLU + MaxPool
2. Conv2d (8 → 16 channels, 3x3 kernel) + ReLU + MaxPool
3. Fully connected layer → 10 class scores

## Setup

This project depends on PyTorch, torchvision, torchmetrics, and tqdm. Install them with:

```bash
pip install torch torchvision torchmetrics tqdm
```

## Usage

### Training

```python
from src.model import Net
from src.dataset import CIFAR10Dataset
from src.train import train
from torch.utils.data import DataLoader

dataset = CIFAR10Dataset(root="./data", train=True, download=True)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

model = Net(in_channels=3, num_classes=10)
model = train(model, loader, epochs=5, learning_rate=0.001)
```

### Notebooks

For a guided, cell-by-cell walkthrough of loading data, defining the network, training, and evaluating it, see `notebooks/train_nn_cifar_10.ipynb`.

## Status

This is a personal learning project for experimenting with CNNs in PyTorch. `src/evaluate.py` is a work in progress.

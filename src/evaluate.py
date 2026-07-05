from model import Net
from dataset import CIFAR10Dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import Accuracy
import torch.optim as optim
from tqdm import tqdm


def evaluate(model: Net, dataset: CIFAR10Dataset):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    correct = 0
    total = 0
    with torch.no_grad():
        for data in dataset:
            inputs, labels = data
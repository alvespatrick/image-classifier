from model import Net
from dataset import DatasetTransformer
import torch
from torch.utils.data import DataLoader

import logging

logger = logging.getLogger(__name__)

def evaluate(
    model: Net,
    dataset: DatasetTransformer,
    batch_size: int = 64,
    num_workers: int = 4,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Evaluating on {device}")
    model = model.to(device)

    testloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            inputs, labels = data
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    logger.info(f"Accuracy: {accuracy:.4f}")
    return accuracy

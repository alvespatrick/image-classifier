from model import Net
from dataset import CIFAR10Dataset
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F

import time
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(
    model: Net, 
    dataset: CIFAR10Dataset, 
    epochs: int = 5, 
    learning_rate: float = 0.001,
    device: torch.device = device
):
    start_time = time.time()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    for epoch in tqdm(range(epochs), desc="Training"):
        pbar = tqdm(dataset, desc=f"Epoch {epoch + 1}/{epochs}")
        running_loss = 0.0
        for i, data in enumerate(dataset, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            
            # zero the parameter gradients
            optimizer.zero_grad()
            
            # forward pass
            outputs = model(inputs)
            
            # compute the loss
            loss = criterion(outputs, labels)
            
            # backward pass
            loss.backward()
            
            # update the model parameters
            optimizer.step()
            
            running_loss += loss.item()
            
            pbar.set_postfix({
                "loss": running_loss / (i + 1)
            })
            
    end_time = time.time()
    print(f'Finished Training in {end_time - start_time:.0f}s')
    return model
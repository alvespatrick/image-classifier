from model import Net
from dataset import DatasetTransformer
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader

import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(
    model: Net, 
    dataset: DatasetTransformer, 
    epochs: int = 5, 
    learning_rate: float = 0.001,
    batch_size: int = 64,
    num_workers: int = 4,
    device: torch.device = device
):
    start_time = time.time()
    print(f"Training on {device}")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Same as the notebook: batch samples so inputs have shape (B, C, H, W)
    trainloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    
    for epoch in range(epochs):
        running_loss = 0.0
        for i, data in enumerate(trainloader):
            inputs, labels = data
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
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

        print(f"Epoch {epoch + 1}/{epochs} - loss: {running_loss / (i + 1):.4f}")
            
    end_time = time.time()
    print(f"Finished Training in {end_time - start_time:.0f}s")
    return model

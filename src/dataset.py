from torch.utils.data import Dataset
from torchvision import datasets
from typing import Optional, Callable

class DatasetTransformer(Dataset):
    def __init__(
        self, 
        root: str = "../data", 
        train: bool = True, 
        transform: Optional[Callable] = None, 
        target_transform: Optional[Callable] = None, 
        download: bool = True
    ):
        self.transform = transform
        self.target_transform = target_transform
        self.download = download
        self.dataset = datasets.CIFAR10(root=root, train=train, download=download, transform=transform, target_transform=target_transform)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]
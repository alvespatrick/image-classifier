from argparse import ArgumentParser
import logging
import os

from src.train import train
from src.evaluate import evaluate
from src.model import Net
from src.dataset import DatasetTransformer

import torch
from torchvision.transforms import v2

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def main(args: ArgumentParser):


    data_path = args.data_path
    
    model_path = args.model_path
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    logger.info(f"Loading dataset from {data_path}")
    dataset = DatasetTransformer(root=data_path, train=True, transform=transform)
    logger.info(f"Loaded {len(dataset)} training samples")
    
    model = Net(in_channels=3, num_classes=10)
    logger.info(f"Loaded model")
    logger.info(f"Training model for {args.epochs} epochs")
    train(
        model=model,
        dataset=dataset,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    logger.info(f"Trained model")
    
    evaluate(
        model=model,
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    
    logger.info(f"Evaluated model")
    logger.info(f"Saving model to {model_path}")
    torch.save(model.state_dict(), model_path)
    logger.info(f"Saved model to {model_path}")

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--data_path", type=str, default="../data")
    parser.add_argument("--model_path", type=str, default="models/cifar_net.pt")
    args = parser.parse_args()
    main(args)

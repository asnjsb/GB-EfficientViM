import os, csv, torch
from pathlib import Path

data_dir = os.getenv("CIFAR_ROOT", "data")


def split(device):
    path = Path(__file__).resolve().parents[1] / "splits" / "cifar100.csv"
    with path.open() as f:
        return torch.tensor(
            [[int(x) for x in row] for row in csv.reader(f)], device=device
        )

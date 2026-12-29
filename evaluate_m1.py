"""Evaluate a saved M1 best.pt on the original validation partition."""

import argparse
import torch
from torch.nn import functional as F
from torchvision.datasets import CIFAR100
from third_party.efficientvim.models import EfficientViM_M1
from gb.data import data_dir, split


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to M1 best.pt")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EfficientViM_M1(num_classes=100)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    )
    model.to(device).eval()
    data = CIFAR100(data_dir, train=True)
    val = split("cpu")[:, 450:].flatten()
    x = torch.from_numpy(data.data)[val]
    y = torch.tensor(data.targets)[val]
    scores = []
    for u in x.split(32):
        u = u.to(device).permute(0, 3, 1, 2).float() / 255
        u = (
            u - u.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / u.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        scores.append(
            model(F.interpolate(u, 224, mode="bilinear", align_corners=False)).cpu()
        )
    top = torch.cat(scores).topk(5).indices
    print(
        f"Top-1 {(top[:,0]==y).float().mean():.2%} | Top-5 {(top==y[:,None]).any(1).float().mean():.2%}"
    )


if __name__ == "__main__":
    main()

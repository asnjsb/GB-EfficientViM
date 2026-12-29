from gb.data import data_dir
from torchvision.datasets import CIFAR100

if __name__ == "__main__":
    print("Training partition:", len(CIFAR100(data_dir, train=True, download=True)))

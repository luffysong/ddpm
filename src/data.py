"""CIFAR-10 data loaders."""

from __future__ import annotations

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def make_cifar10_loader(
    root: str = "data",
    batch_size: int = 128,
    num_workers: int = 4,
    train: bool = True,
    download: bool = True,
    augment: bool = True,
) -> DataLoader:
    transform_list = []
    if train and augment:
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
    transform_list.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    dataset = datasets.CIFAR10(
        root=root,
        train=train,
        download=download,
        transform=transforms.Compose(transform_list),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=train,
        persistent_workers=num_workers > 0,
    )

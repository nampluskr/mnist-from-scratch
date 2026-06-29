# src/data/dataset.py: Generic dataset class with optional per-sample transform support.

from torch.utils.data import Dataset as TorchDataset


class Dataset(TorchDataset):
    """Generic dataset that stores images and optional labels with per-sample transforms."""

    def __init__(self, images, labels=None, transform=None, target_transform=None):
        self.images = images
        self.targets = labels
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        if self.transform is not None:
            image = self.transform(image)
        if self.targets is None:
            return image
        label = self.targets[idx]
        if self.target_transform is not None:
            label = self.target_transform(label)
        return image, label

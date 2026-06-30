# src/core/factory.py: Factory functions for creating data pipeline objects.

import numpy as np
from src.data.mnist import load_images, load_labels
from src.data.dataset import Dataset
from src.data.dataloader import Dataloader
from src.data.transforms import Compose, Rescale, Flatten, Reshape, OneHot, Binarize, Regress, ToImage
from src.models.mlp import MLP
from src.models.cnn import CNN
from src.wrappers.multiclass_classifier import MulticlassClassifier
from src.wrappers.binary_classifier import BinaryClassifier
from src.wrappers.regressor import Regressor


def get_inverse_transform(model_type):
    """Return ToImage transform for converting model-input images to display format."""
    return ToImage()


def get_transform(model_type):
    """Return a per-sample image transform for the given model type."""
    if model_type == "cnn":
        return Compose([Rescale(), Reshape((1, 28, 28))])
    return Compose([Rescale(), Flatten()])


def get_target_transform(task):
    """Return a per-sample label transform for the given task."""
    if task == "multiclass":
        return OneHot()
    elif task == "binary":
        return Binarize()
    return Regress()


def get_dataset(split, task, model_type, data_dir):
    """Return a Dataset for the given task, model type, and split."""
    return Dataset(
        images=load_images(split, data_dir),
        labels=load_labels(split, data_dir),
        transform=get_transform(model_type),
        target_transform=get_target_transform(task),
    )


def get_dataloader(split, task, model_type, data_dir,
                   labeled=True, batch_size=32, seed=42):
    """Return a Dataloader for the given task, model type, and split."""
    return Dataloader(
        split,
        dataset=Dataset(
            images=load_images(split, data_dir),
            labels=load_labels(split, data_dir) if labeled else None,
            transform=get_transform(model_type),
            target_transform=get_target_transform(task) if labeled else None,
        ),
        batch_size=batch_size,
        seed=seed,
    )


def get_model(task, model_type):
    """Return an MLP or CNN model configured for the given task."""
    out_features = {"multiclass": 10, "binary": 1, "regression": 1}[task]
    if model_type == "mlp":
        return MLP(in_features=784, out_features=out_features)
    return CNN(in_channels=1, out_features=out_features)


def get_wrapper(task, model_type, optimizer=None, device=None):
    """Return a task-specific wrapper with a freshly built model."""
    if device in ("cuda", "gpu"):
        import cupy as cp
        xp = cp
    elif device is None:
        try:
            import cupy as cp
            cp.array([0])
            xp = cp
        except Exception:
            xp = np
    else:
        xp = np
    model = get_model(task, model_type)
    if task == "multiclass":
        return MulticlassClassifier(model, optimizer=optimizer, xp=xp)
    elif task == "binary":
        return BinaryClassifier(model, optimizer=optimizer, xp=xp)
    return Regressor(model, optimizer=optimizer, xp=xp)


def get_samples(split, task, model_type, data_dir,
                indices=None, num_samples=None, shuffle=False, seed=42, labeled=True):
    """Return a batch of samples selected by indices or count as stacked arrays."""
    dataset = get_dataset(split, task, model_type, data_dir)
    if indices is not None:
        idx = indices
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(dataset)).tolist() if shuffle else list(range(len(dataset)))
        if num_samples is not None:
            idx = idx[:num_samples]
    samples = [dataset[i] for i in idx]
    images, labels = zip(*samples)
    return np.stack(images), np.stack(labels)

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

SEED = 42

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def load_cifar10(root="data"):
    # raw images as tensors in [0, 1]; normalization is applied later in make_loaders
    to_tensor = transforms.ToTensor()
    train = datasets.CIFAR10(root, train=True, download=True, transform=to_tensor)
    test = datasets.CIFAR10(root, train=False, download=True, transform=to_tensor)
    return train, test


def split_train_val(full_train, val_size=5000, seed=SEED):
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(seed)
    train, val = random_split(full_train, [train_size, val_size], generator=generator)
    return train, val


def compute_channel_stats(ds, batch_size=1000):
    # per-channel mean and std over every pixel of every image in ds
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    total = torch.zeros(3, dtype=torch.float64)
    total_sq = torch.zeros(3, dtype=torch.float64)
    pixels = 0
    for images, _ in loader:
        images = images.double()
        total += images.sum(dim=(0, 2, 3))
        total_sq += (images ** 2).sum(dim=(0, 2, 3))
        pixels += images.shape[0] * images.shape[2] * images.shape[3]
    mean = total / pixels
    # clamp guards against tiny negative values from floating point error
    std = (total_sq / pixels - mean ** 2).clamp(min=0).sqrt()
    return mean.tolist(), std.tolist()


class NormalizedDataset(Dataset):
    """Wraps a dataset and normalizes each image with fixed per-channel statistics."""

    def __init__(self, ds, mean, std):
        self.ds = ds
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        # a channel with zero spread would divide by zero, so it is left unscaled
        std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.where(std > 0, std, torch.ones_like(std))

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        image, label = self.ds[i]
        return (image - self.mean) / self.std, label


def make_loaders(batch_size=128, root="data", val_size=5000):
    full_train, test = load_cifar10(root)
    train, val = split_train_val(full_train, val_size=val_size)
    # statistics come from the training split only, so validation and test stay unseen
    mean, std = compute_channel_stats(train)
    return {
        "train": DataLoader(NormalizedDataset(train, mean, std), batch_size=batch_size, shuffle=True),
        "val": DataLoader(NormalizedDataset(val, mean, std), batch_size=batch_size, shuffle=False),
        "test": DataLoader(NormalizedDataset(test, mean, std), batch_size=batch_size, shuffle=False),
        "mean": mean,
        "std": std,
    }


def _labels(ds):
    # reads labels without decoding images when the dataset exposes them
    if isinstance(ds, Subset):
        parent = _labels(ds.dataset)
        return [parent[i] for i in ds.indices]
    if hasattr(ds, "targets"):
        return list(ds.targets)
    if hasattr(ds, "tensors"):
        return ds.tensors[1].tolist()
    return [int(ds[i][1]) for i in range(len(ds))]


def class_distribution(ds):
    counts = {name: 0 for name in CLASSES}
    for label in _labels(ds):
        counts[CLASSES[int(label)]] += 1
    return counts

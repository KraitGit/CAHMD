"""Image datasets in [-1, 1] and their missingness masks."""

import io
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data import ImputationDataset

log = logging.getLogger(__name__)

HF_DATASETS = {"celeba": "flwrlabs/celeba", "tiny_imagenet": "zh-plus/tiny-imagenet"}
HF_IMAGE_SIZE = 64


@dataclass
class ImageMeta:
    name: str
    image_shape: tuple  # (C, H, W)


def _to_unit_range(images_uint8):
    """(N, C, H, W) uint8 -> (N, C * H * W) float32 in [-1, 1]."""
    return (images_uint8.astype(np.float32) / 127.5 - 1.0).reshape(len(images_uint8), -1)


def _load_torchvision(name, data_dir):
    from torchvision import datasets

    builder = {"fmnist": datasets.FashionMNIST, "cifar10": datasets.CIFAR10}[name]
    splits = [builder(str(data_dir), train=train, download=True) for train in (True, False)]
    if name == "fmnist":
        train, test = (split.data.numpy()[:, None] for split in splits)
    else:
        train, test = (split.data.transpose(0, 3, 1, 2) for split in splits)
    return _to_unit_range(train), _to_unit_range(test), train.shape[1:]


def _decode(item, size):
    from PIL import Image

    with Image.open(io.BytesIO(item["bytes"])) as image:
        image = image.convert("RGB").resize((size, size), Image.BICUBIC)
        return (np.asarray(image, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1).reshape(-1)


def _load_huggingface(name, data_dir, size=HF_IMAGE_SIZE):
    """Download a parquet image dataset from the Hugging Face hub and cache it as resized arrays."""
    cache = data_dir / f"{size}x{size}"
    paths = {split: cache / f"{split}.npy" for split in ("train", "test")}
    if not all(path.exists() for path in paths.values()):
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial

        import pyarrow.parquet as pq
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(repo_id=HF_DATASETS[name], repo_type="dataset"))
        files = {"train": [], "test": [], "valid": []}
        for path in sorted(snapshot.rglob("*.parquet")):
            split = next((s for s in files if s in path.name.lower()), None)
            if split is not None:
                files[split].append(path)
        files["test"] = files["test"] or files["valid"]  # Tiny-ImageNet ships a validation split only

        cache.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
            for split, path in paths.items():
                rows = sum(pq.ParquetFile(str(f)).metadata.num_rows for f in files[split])
                log.info("caching %s %s (%d images) -> %s", name, split, rows, path)
                partial_path = path.with_suffix(".partial.npy")  # renamed when complete, so a killed run is redone
                out = np.lib.format.open_memmap(
                    str(partial_path), mode="w+", dtype=np.float32, shape=(rows, 3 * size * size)
                )
                row = 0
                for file in files[split]:
                    for batch in pq.ParquetFile(str(file)).iter_batches(batch_size=1024, columns=["image"]):
                        decoded = list(pool.map(partial(_decode, size=size), batch.column(0).to_pylist(), chunksize=64))
                        out[row : row + len(decoded)] = decoded
                        row += len(decoded)
                out.flush()
                del out
                partial_path.replace(path)
    return np.load(paths["train"]), np.load(paths["test"]), (3, size, size)


def load_images(name, root):
    """Return (train, test) arrays of shape (N, C * H * W) in [-1, 1] and the image shape."""
    data_dir = Path(root) / name
    data_dir.mkdir(parents=True, exist_ok=True)
    if name in {"fmnist", "cifar10"}:
        return _load_torchvision(name, data_dir)
    if name in HF_DATASETS:
        return _load_huggingface(name, data_dir)
    raise ValueError(f"Unknown image dataset: {name} (use: fmnist | cifar10 | celeba | tiny_imagenet)")


def make_image_mask(kind, images, image_shape, ratio, seed, mnar_slope=7.0, mnar_offset=0.6):
    """Missingness mask (True = missing) of shape (N, C * H * W).

    block - one square per image covering `ratio` of the pixels
    mcar  - pixels missing independently with probability `ratio`
    mnar  - self-masking: P(missing | x) = sigmoid(slope * (x - offset)) for x rescaled to [0, 1]
    """
    C, H, W = image_shape
    n = len(images)
    rng = np.random.default_rng(seed)

    if kind == "mnar":
        mask = np.empty((n, C * H * W), dtype=bool)
        for start in range(0, n, 10000):
            values = np.asarray(images[start : start + 10000], dtype=np.float32) * 0.5 + 0.5
            prob = 1.0 / (1.0 + np.exp(-mnar_slope * (values - mnar_offset)))
            mask[start : start + 10000] = rng.random(prob.shape, dtype=np.float32) < prob
        return mask

    if kind == "mcar":
        pixels = rng.random((n, H, W), dtype=np.float32) < ratio
    elif kind == "block":
        side = max(1, min(int(round((ratio * H * W) ** 0.5)), H, W))
        pixels = np.zeros((n, H, W), dtype=bool)
        for i in range(n):
            top = int(rng.integers(0, H - side + 1))
            left = int(rng.integers(0, W - side + 1))
            pixels[i, top : top + side, left : left + side] = True
    else:
        raise ValueError(f"Unknown image mask: {kind} (use: block | mcar | mnar)")
    return np.repeat(pixels[:, None], C, axis=1).reshape(n, C * H * W)


def build_datasets(cfg):
    data = cfg.data
    train, test, image_shape = load_images(data.name, data.root)
    seed = int(cfg.seed) + 1000 * int(data.split)
    kwargs = dict(ratio=data.ratio / 100.0, mnar_slope=data.mnar_slope, mnar_offset=data.mnar_offset)
    train_mask = make_image_mask(data.mask, train, image_shape, seed=seed + 1, **kwargs)
    test_mask = make_image_mask(data.mask, test, image_shape, seed=seed + 2, **kwargs)
    log.info("%s | mask=%s | missing: train %.3f, test %.3f", data.name, data.mask, train_mask.mean(), test_mask.mean())
    meta = ImageMeta(name=data.name, image_shape=tuple(int(v) for v in image_shape))
    splits = {
        "train": ImputationDataset(x_cont=train, miss_cont=train_mask),
        "test": ImputationDataset(x_cont=test, miss_cont=test_mask),
    }
    return splits, meta


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download and cache an image dataset.")
    parser.add_argument("--name", required=True, choices=["fmnist", "cifar10", "celeba", "tiny_imagenet"])
    parser.add_argument("--root", default="datasets/image")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train_images, test_images, shape = load_images(args.name, args.root)
    print(f"{args.name}: train {train_images.shape}, test {test_images.shape}, image shape {tuple(shape)}")
